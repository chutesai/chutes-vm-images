"""The SEV-SNP GPU firmware ``firmware/OVMF.amdsev.1g.fd`` (the ``gpu`` variant of the
``amd-sev-checked`` recipe) and its source-built provenance record; a recipe name or flag other
than ``amd-sev-checked`` reaches no build.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[2]
FIRMWARE = REPO / "firmware"
# The committed gpu variant.
SNP_GPU_FIRMWARE_SHA256 = (
    "9788c5933fdc7d9881ab13f66d7ee8aa1a1f0773ea1003553fd62971e6cfbc60"
)
# The committed cpu variant.
CPU_SNP_FIRMWARE_SHA256 = (
    "5ad8f261368a1f85110e2ce67d56b2a03962963c7c10d23dcabc8cd05a7aca55"
)
# The edk2 toolchain image both checked variants are built in is read from the declared lock: the
# reproducible image of firmware/Dockerfile.edk2-toolchain, named by digest only (never pulled).
DIGEST_REFERENCE = re.compile(r"chutes-guest-boot/edk2-toolchain@sha256:[0-9a-f]{64}")
UPSTREAM_IMAGE = (
    "ubuntu:26.04@sha256:"
    "da6fc2be547864451aa253836dd926da33623312df4a9a243e35dc877c378a78"
)


def _builder():
    spec = importlib.util.spec_from_file_location(
        "gpu_firmware_build_reproducible", FIRMWARE / "build-reproducible.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _contract():
    spec = importlib.util.spec_from_file_location(
        "gpu_reproduction_contract",
        REPO / "guest-tools/scripts/reproduction_contract.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_committed_bytes_equal_their_pin_and_provenance():
    data = (FIRMWARE / "OVMF.amdsev.1g.fd").read_bytes()
    pin = (FIRMWARE / "OVMF.amdsev.1g.fd.sha256").read_text()
    assert pin == SNP_GPU_FIRMWARE_SHA256 + "\n"
    assert len(data) == 4194304
    assert hashlib.sha256(data).hexdigest() == SNP_GPU_FIRMWARE_SHA256
    raw = (FIRMWARE / "OVMF.amdsev.1g.fd.provenance.json").read_bytes()
    provenance = json.loads(raw)
    # Canonical compact bytes of chutes.firmware-input.v1, as for the committed TDVF record.
    assert (
        raw
        == (
            json.dumps(provenance, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
    )
    # The source-built record of the gpu variant: the declared lock's recipe inputs, its toolchain
    # image and canonical digest, and its two build records.
    lock_path = FIRMWARE / "reproduction-lock.amdsev-checked-gpu.json"
    lock = json.loads(lock_path.read_bytes())
    assert lock["status"] == "declared"
    assert lock["expected_sha256"] == SNP_GPU_FIRMWARE_SHA256
    assert provenance == {
        "build_container_digest": lock["container_image"],
        "build_flags": ["-D", "SDCARD_ENABLE=FALSE"],
        "deviations": [dict(item) for item in _builder().AMD_SEV_DEVIATIONS],
        "dsc": "OvmfPkg/AmdSev/AmdSevX64.dsc",
        "edk2_commit": "b03a21a63e3bd001f52c527e5a57feddb53a690b",
        "edk2_dir": "/tmp/edk2-tdvf-build",
        "edk2_tag": "edk2-stable202605",
        "filename": "OVMF.amdsev.1g.fd",
        "patches": lock["patches"],
        "platform_table_guard": "ovmf-fwcfg-transcript-v1",
        "reproduced": True,
        "reproduction": lock["records"],
        "schema": "chutes.firmware-input.v1",
        "sha256": SNP_GPU_FIRMWARE_SHA256,
        "source": "source-built",
        # The canonical lock digest, artifact_inputs_sha256 (the build records' inputs digest), not
        # the lock file's digest.
        "toolchain_lock": {
            "path": "firmware/reproduction-lock.amdsev-checked-gpu.json",
            "sha256": _contract().artifact_inputs_sha256(lock),
        },
        "version": 1,
    }
    assert DIGEST_REFERENCE.fullmatch(lock["container_image"]), lock["container_image"]
    # The two build records bind the lock (its container image included) by its inputs digest.
    for record in lock["records"]:
        assert record["inputs_sha256"] == _contract().artifact_inputs_sha256(lock)
    assert len({item["builder_public_key_sha256"] for item in lock["records"]}) == 2
    assert {item["output_sha256"] for item in lock["records"]} == {
        SNP_GPU_FIRMWARE_SHA256
    }
    # Both deviations as exact edits: the 1G page tables and the empty GRUB.
    assert [item["path"] for item in provenance["deviations"]] == [
        "OvmfPkg/AmdSev/AmdSevX64.dsc",
        "OvmfPkg/AmdSev/Grub/grub.efi",
    ]
    assert "PcdUse1GPageTable|TRUE" in provenance["deviations"][0]["line"]


def test_the_cpu_snp_firmware_pin_is_the_cpu_variant():
    """The CPU pin is the checked cpu variant, distinct from the GPU pin."""
    assert (
        FIRMWARE / "OVMF.amdsev.fd.sha256"
    ).read_text() == CPU_SNP_FIRMWARE_SHA256 + "\n"
    assert CPU_SNP_FIRMWARE_SHA256 != SNP_GPU_FIRMWARE_SHA256


def test_an_unknown_recipe_refuses_before_any_build(tmp_path, capsys):
    builder = _builder()
    assert builder.RECIPES == ("amd-sev-checked",)
    # The checked gpu variant carries the two upstream deviations and the shared DSC edit.
    assert [item["path"] for item in builder.CHECKED_VARIANTS["gpu"]] == [
        "OvmfPkg/AmdSev/AmdSevX64.dsc",
        "OvmfPkg/AmdSev/Grub/grub.efi",
    ]
    assert builder._AMD_SEV_DSC_EDIT in builder.amd_sev_checked_recipe("gpu")
    # A prefix of the recipe name is not the recipe.
    with pytest.raises(ValueError, match="unknown firmware recipe 'amd-sev'"):
        builder.validate_lock({}, "amd-sev")

    def forbidden(*args, **kwargs):
        raise AssertionError("no git, docker or build may run for an unknown recipe")

    with (
        patch.object(builder.subprocess, "check_output", forbidden),
        patch.object(builder.subprocess, "run", forbidden),
        pytest.raises(SystemExit) as refused,
    ):
        builder.main(
            [
                "--recipe",
                "amd-sev",
                "--lock",
                str(tmp_path / "lock.json"),
                "--source",
                str(tmp_path),
                "--output",
                str(tmp_path / "OVMF.fd"),
            ]
        )
    assert refused.value.code == 2
    assert "invalid choice: 'amd-sev'" in capsys.readouterr().err
    assert not (tmp_path / "OVMF.fd").exists()


def _dsc_edit_snippet(builder) -> str:
    # The checked gpu variant's copy of the 1 GiB DSC edit (the cpu variant applies none).
    script = builder.amd_sev_checked_recipe("gpu")
    heredoc = "python3 - <<'PY'\n" + builder._AMD_SEV_DSC_EDIT + "PY\n"
    assert script.count(heredoc) == 1
    assert heredoc not in builder.amd_sev_checked_recipe("cpu")
    return builder._AMD_SEV_DSC_EDIT


@pytest.mark.parametrize("eol", ["\r\n", "\n"])
def test_the_dsc_deviation_inserts_one_line_in_the_files_own_line_ending(tmp_path, eol):
    builder = _builder()
    dsc = tmp_path / "OvmfPkg/AmdSev/AmdSevX64.dsc"
    dsc.parent.mkdir(parents=True)
    original = eol.join(
        ["[Defines]", "  X = 1", "[PcdsFixedAtBuild]", "  gA.PcdB|TRUE", ""]
    )
    dsc.write_bytes(original.encode())
    snippet = _dsc_edit_snippet(builder)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    run = subprocess.run(
        [sys.executable, "-"],
        input=snippet,
        text=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
    )
    assert run.returncode == 0, run.stderr
    expected = eol.join(
        [
            "[Defines]",
            "  X = 1",
            "[PcdsFixedAtBuild]",
            "  gEfiMdeModulePkgTokenSpaceGuid.PcdUse1GPageTable|TRUE",
            "  gA.PcdB|TRUE",
            "",
        ]
    )
    assert dsc.read_bytes() == expected.encode()
    # A second application refuses (the checkout copy is edited exactly once).
    again = subprocess.run(
        [sys.executable, "-"],
        input=snippet,
        text=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
    )
    assert again.returncode != 0 and "already sets PcdUse1GPageTable" in again.stderr


def test_build_firmware_refuses_a_prefix_of_its_flag(tmp_path):
    # --amd-sev, a prefix of --amd-sev-checked, is an unknown argument; no builder, package
    # manager, sudo or network tool is reached (the stubs fail loudly).
    fake = tmp_path / "bin"
    fake.mkdir()
    for tool in ("python3", "sudo", "apt-get", "git", "docker"):
        (fake / tool).write_text(f"#!/bin/sh\necho unexpected {tool} >&2\nexit 97\n")
    for path in fake.iterdir():
        path.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{fake}:{os.environ.get('PATH', '')}",
        "EDK2_DIR": str(tmp_path / "edk2"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        ["bash", str(FIRMWARE / "build-firmware.sh"), "--amd-sev"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "Unknown argument: --amd-sev" in result.stdout
    assert "unexpected" not in result.stderr
