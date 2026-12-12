"""The GPU boot gate on an SEV-SNP GPU image.

The measured source manifest's ``tee_type`` must equal the TEE of the guest's device node, read by
``device_tee_type()``, never ``detect_tee_type()`` (whose ``CHUTES_TEE_TYPE`` override comes first).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from chutes_agent import gpu_boot_gate
from chutes_agent.gpu_boot_gate import GpuBootGateError, device_tee_type, verify_boot

from tests.unit.test_gpu_artifact_gate import (
    SNP_PLATFORM_TABLES_TOKEN,
    _fixture,
    _verify,
    _workload_fixture,
)

NODES = {"tdx": "dev/tdx_guest", "sev-snp": "dev/sev-guest"}


def _device_root(tmp_path: Path, *tees: str) -> Path:
    root = tmp_path / ("devices-" + "-".join(tees or ("none",)))
    (root / "dev").mkdir(parents=True, exist_ok=True)
    for tee in tees:
        (root / NODES[tee]).touch()
    return root


def _set_source_tee(source: Path, tee_type: str) -> None:
    manifest = json.loads(source.read_bytes())
    manifest["tee_type"] = tee_type
    source.write_text(json.dumps(manifest, sort_keys=True))


def _verify_snp(
    tmp_path,
    *,
    source_tee="sev-snp",
    devices=("sev-snp",),
    cmdline=None,
    platform_tables_token=SNP_PLATFORM_TABLES_TOKEN,
    debug_console=False,
):
    """The workload gate on an SEV-SNP image whose measured sidecar carries the platform-table
    token unless a test passes ``platform_tables_token=None``."""

    tmp_path.mkdir(parents=True, exist_ok=True)
    claims, fixture_cmdline, config, public_key, source, absence = _workload_fixture(
        tmp_path,
        platform_tables_token=platform_tables_token,
        debug_console=debug_console,
    )
    _set_source_tee(source, source_tee)
    manifest, root = absence
    return verify_boot(
        command_line=fixture_cmdline if cmdline is None else cmdline(fixture_cmdline),
        config_dir=config,
        public_key_path=public_key,
        source_manifest_path=source,
        miner_absence_path=manifest,
        absence_root=root,
        now=datetime(2026, 8, 24, 12, 10, tzinfo=timezone.utc),
        device_root=_device_root(tmp_path, *devices),
    )


@pytest.mark.parametrize(
    ("devices", "expected"),
    [
        (("tdx",), "tdx"),
        (("sev-snp",), "sev-snp"),
        ((), None),
        (("tdx", "sev-snp"), None),
    ],
    ids=["tdx", "sev-snp", "neither", "both"],
)
def test_the_device_node_decides_the_guest_tee(tmp_path, devices, expected):
    root = _device_root(tmp_path, *devices)
    if expected is None:
        with pytest.raises(GpuBootGateError, match="exactly one TEE guest device node"):
            device_tee_type(root=root)
    else:
        assert device_tee_type(root=root) == expected


def test_an_snp_manifest_on_an_snp_guest_passes_the_workload_gate(tmp_path):
    mode, envelope, environment = _verify_snp(tmp_path)
    assert mode == "platform"
    assert envelope["schema"] == "chutes.gpu-signed-workload-launch-claims.v1"
    assert environment


@pytest.mark.parametrize(
    ("source_tee", "devices"),
    [
        ("sev-snp", ("tdx",)),
        ("tdx", ("sev-snp",)),
        ("sev-snp", ()),
        ("sev-snp", ("tdx", "sev-snp")),
    ],
    ids=[
        "snp-manifest-tdx-device",
        "tdx-manifest-snp-device",
        "no-device",
        "both-devices",
    ],
)
def test_a_manifest_device_mismatch_or_ambiguity_is_refused(
    tmp_path, source_tee, devices
):
    with pytest.raises(GpuBootGateError, match="TEE device node|device node"):
        _verify_snp(tmp_path, source_tee=source_tee, devices=devices)


def test_an_unknown_manifest_tee_is_refused(tmp_path):
    with pytest.raises(GpuBootGateError, match="source identity is invalid"):
        _verify_snp(tmp_path, source_tee="amd-snp")


def test_the_tee_type_override_never_changes_the_verdict(tmp_path, monkeypatch):
    monkeypatch.setenv("CHUTES_TEE_TYPE", "tdx")
    assert _verify_snp(tmp_path / "match")[0] == "platform"
    with pytest.raises(GpuBootGateError, match="TEE device node"):
        _verify_snp(tmp_path / "mismatch", source_tee="tdx", devices=("sev-snp",))


def test_the_firmware_initrd_rule_applies_unchanged_on_snp(tmp_path):
    # Exactly one firmware-synthesized ``initrd=initrd`` token, at either end.
    assert _verify_snp(tmp_path / "prefix")[0] == "platform"
    suffix = _verify_snp(
        tmp_path / "suffix",
        cmdline=lambda line: line.removeprefix("initrd=initrd ") + " initrd=initrd",
    )
    assert suffix[0] == "platform"
    for name, mutate in (
        ("bare", lambda line: line.removeprefix("initrd=initrd ")),
        ("twice", lambda line: f"initrd=initrd {line}"),
    ):
        with pytest.raises(GpuBootGateError, match="initrd load option"):
            _verify_snp(tmp_path / name, cmdline=mutate)


def test_v1_claims_fail_the_v1_branch_on_an_snp_image(tmp_path, monkeypatch):
    # The SEV-SNP line carries its token, so the V1 branch is what refuses.
    claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path, platform_tables_token=SNP_PLATFORM_TABLES_TOKEN
    )
    _set_source_tee(source, "sev-snp")
    snp_root = _device_root(tmp_path, "sev-snp")
    monkeypatch.setattr(
        "tests.unit.test_gpu_artifact_gate._tdx_device_root", lambda _root: snp_root
    )
    with pytest.raises(GpuBootGateError, match="GPU claim mode, TEE, source"):
        _verify(cmdline, config, public_key, source, absence)


def test_the_measured_tee_helper_binds_manifest_and_device(tmp_path, monkeypatch):
    *_rest, source, _absence = _workload_fixture(tmp_path)
    _set_source_tee(source, "sev-snp")
    snp_root = _device_root(tmp_path, "sev-snp")
    assert (
        gpu_boot_gate.measured_gpu_tee_type(source, device_root=snp_root) == "sev-snp"
    )
    monkeypatch.setattr(gpu_boot_gate, "SOURCE_MANIFEST_PATH", source)
    monkeypatch.setattr(gpu_boot_gate, "GUEST_ROOT", snp_root)
    assert gpu_boot_gate.measured_gpu_tee_type() == "sev-snp"
    monkeypatch.setattr(gpu_boot_gate, "GUEST_ROOT", _device_root(tmp_path, "tdx"))
    with pytest.raises(GpuBootGateError, match="TEE device node"):
        gpu_boot_gate.measured_gpu_tee_type()


# --- the SEV-SNP line carries efi=noruntime and exactly one token ----------------------------


def test_the_snp_gate_admits_the_tokened_line_with_and_without_the_console(tmp_path):
    mode, envelope, _environment = _verify_snp(tmp_path / "release")
    assert mode == "platform"
    # A diagnostic image (declared console) carries the console token after the token.
    mode, _envelope, _environment = _verify_snp(
        tmp_path / "console", debug_console=True
    )
    assert mode == "platform"
    assert envelope["claims"]["mode_cmdline_sha256"]


def test_a_signed_snp_sidecar_without_its_token_never_boots(tmp_path):
    # A SEV-SNP line without the token: the claims sign it exactly, the grammar refuses it.
    with pytest.raises(GpuBootGateError, match="exactly one platform-table token"):
        _verify_snp(tmp_path, platform_tables_token=None)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda line: line.replace(
            f" {SNP_PLATFORM_TABLES_TOKEN}",
            f" {SNP_PLATFORM_TABLES_TOKEN} {SNP_PLATFORM_TABLES_TOKEN}",
            1,
        ),
        lambda line: line.replace(" efi=noruntime", "", 1),
        lambda line: line.replace("efi=noruntime", "efi=runtime", 1),
        lambda line: line.replace(
            f"efi=noruntime {SNP_PLATFORM_TABLES_TOKEN}",
            f"{SNP_PLATFORM_TABLES_TOKEN} efi=noruntime",
            1,
        ),
    ],
    ids=["two-tokens", "no-efi", "efi=runtime", "token-before-efi"],
)
def test_the_snp_gate_refuses_a_mutated_token_or_efi(tmp_path, mutation):
    # The grammar refuses before the signed command-line hash is compared.
    with pytest.raises(
        GpuBootGateError,
        match="immutable GPU dm-verity contract|exactly one platform-table token",
    ):
        _verify_snp(tmp_path, cmdline=mutation)
