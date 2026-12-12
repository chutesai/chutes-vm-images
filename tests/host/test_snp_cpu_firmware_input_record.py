"""The CPU SEV-SNP firmware has an in-tree firmware-input record.

The CPU SEV-SNP firmware ``firmware/OVMF.amdsev.fd`` is the ``cpu`` variant of the
``amd-sev-checked`` recipe, built from edk2-stable202605 with the four patches and the locked
build flags its lock names. The record ``firmware/OVMF.amdsev.fd.provenance.json``
(``chutes.firmware-input.v1``) is the source-built record -- the recipe's source, deviations,
build flags and patches, the platform-table guard it carries -- beside the committed pin. Its
build-step values come from the declared lock: the digest, the derived toolchain image, the
lock's path and canonical digest, its two build records and ``reproduced: true``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

from chutes.host.profiles import Ubuntu2604SnpProfile

REPO = Path(__file__).resolve().parents[2]
FIRMWARE = REPO / "firmware"
RECORD = FIRMWARE / "OVMF.amdsev.fd.provenance.json"
LOCK = FIRMWARE / "reproduction-lock.amdsev-checked-cpu.json"
NOT_DECLARED = "not-declared"
# The checked cpu variant the build step declared.
CPU_FIRMWARE_SHA256 = "5ad8f261368a1f85110e2ce67d56b2a03962963c7c10d23dcabc8cd05a7aca55"


def _artifact_inputs_sha256(lock: dict) -> str:
    """``reproduction_contract.artifact_inputs_sha256``: a build lock's canonical digest without
    its declaration fields (the digest its build records sign and the build-input locks name).
    """
    spec = importlib.util.spec_from_file_location(
        "reproduction_contract_for_record",
        REPO / "guest-tools/scripts/reproduction_contract.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.artifact_inputs_sha256(lock)


def _record() -> dict:
    payload = RECORD.read_bytes()
    record = json.loads(payload)
    # The committed records' pattern: canonical compact sorted-key ASCII JSON plus a newline.
    assert payload == (
        json.dumps(
            record,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )
    return record


def test_the_cpu_snp_firmware_record_matches_the_pin_and_the_profile():
    record = _record()
    pin = (FIRMWARE / "OVMF.amdsev.fd.sha256").read_text(encoding="ascii").strip()
    assert record["schema"] == "chutes.firmware-input.v1"
    assert record["version"] == 1
    assert record["filename"] == "OVMF.amdsev.fd"
    assert record["sha256"] == pin == CPU_FIRMWARE_SHA256
    assert record["source"] == "source-built"
    assert record["reproduced"] is True
    # The profile names the committed firmware and its pin as read, and no deb.
    ovmf = Ubuntu2604SnpProfile().ovmf
    assert ovmf.filename == record["filename"] and ovmf.fd_sha256 == pin
    assert not hasattr(ovmf, "deb_url") and "distribution_package" not in record
    # The record names exactly the cpu variant's locked recipe inputs.
    lock = json.loads(LOCK.read_bytes())
    for key in ("dsc", "edk2_dir", "deviations", "build_flags", "patches"):
        assert record[key] == lock[key], key
    assert lock["variant"] == "cpu"
    # The committed bytes are the declared digest (a tracked file equal to its pin).
    assert hashlib.sha256((FIRMWARE / "OVMF.amdsev.fd").read_bytes()).hexdigest() == pin
    # The SNP GPU firmware keeps its own (different) record and pin.
    gpu = json.loads((FIRMWARE / "OVMF.amdsev.1g.fd.provenance.json").read_bytes())
    assert gpu["filename"] == "OVMF.amdsev.1g.fd" and gpu["sha256"] != pin


def test_the_record_declares_nothing_it_does_not_know():
    """Every build-step value comes from the declared lock -- the digest, the derived
    toolchain image, the lock (its path and canonical digest) and its two build records."""
    record = _record()
    assert set(record) == {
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
    assert record["edk2_tag"] == "edk2-stable202605"
    assert record["edk2_commit"] == "b03a21a63e3bd001f52c527e5a57feddb53a690b"
    assert record["platform_table_guard"] == "ovmf-fwcfg-transcript-v1"
    lock = json.loads(LOCK.read_bytes())
    assert lock["status"] == "declared"
    # The source-built record's edk2 commit is the declared lock's.
    assert lock["edk2_commit"] == record["edk2_commit"]
    assert record["sha256"] == lock["expected_sha256"] == CPU_FIRMWARE_SHA256
    assert record["build_container_digest"] == lock["container_image"]
    # The toolchain lock is named by its
    # canonical lock digest -- artifact_inputs_sha256, the build records' inputs digest -- so a
    # re-declaration of the same inputs leaves the record unchanged (not the lock file's digest).
    assert record["toolchain_lock"] == {
        "path": "firmware/reproduction-lock.amdsev-checked-cpu.json",
        "sha256": _artifact_inputs_sha256(lock),
    }
    assert (
        record["toolchain_lock"]["sha256"]
        != hashlib.sha256(LOCK.read_bytes()).hexdigest()
    )
    assert {item["inputs_sha256"] for item in lock["records"]} == {
        record["toolchain_lock"]["sha256"]
    }
    assert record["reproduction"] == lock["records"]
    assert len(record["reproduction"]) == 2
    assert {item["output_sha256"] for item in record["reproduction"]} == {
        record["sha256"]
    }
    assert NOT_DECLARED not in json.dumps(record)
    # The committed sev-snp-measure lock is the not-declared placeholder.
    lock = json.loads(
        (REPO / "guest-tools/requirements/sev-snp-measure.lock.json").read_bytes()
    )
    assert lock["status"] == NOT_DECLARED
