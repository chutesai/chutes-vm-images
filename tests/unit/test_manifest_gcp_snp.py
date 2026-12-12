"""GCP SNP manifests must pin vtpm_pcrs (fail closed).

On GCP the SNP launch measurement attests only Google firmware, so a manifest without pinned GCE
vTPM PCRs could not verify which image is running; the manifest model and the generator refuse
that shape.
"""

import importlib.util
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO = Path(__file__).resolve().parents[2]
_ATTEST_SRC = _REPO / "src" / "chutes-attest"
if str(_ATTEST_SRC) not in sys.path:
    sys.path.insert(0, str(_ATTEST_SRC))

from chutes_attest import manifest as manifest_module  # noqa: E402
from chutes_attest.manifest import (  # noqa: E402
    ManifestSignatureError,
    MeasurementManifest,
    verify_manifest_key_signature,
)


def _load_generator():
    """Load the hyphen-named generator script as a module by path."""
    path = _REPO / "host-tools" / "scripts" / "build-measurement-manifest.py"
    spec = importlib.util.spec_from_file_location("build_measurement_manifest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SNP_BLOCK = {
    "measurement": "F" * 96,
    "policy": 0x30000,
    "processor_model": "Genoa",
    "min_tcb": {"bootloader": 7, "tee": 0, "snp": 23, "microcode": 72},
    "expected_vmpl": 0,
}
_GCP_FLAGS = {"2": True, "3": False, "4": False, "5": False}
_GCP_FLAG_ARGS = ["2=true", "3=false", "4=false", "5=false"]
# The generator requires exactly PCR4/PCR7/PCR8/PCR9 for GCP SNP.
_GCP_PCR_ARGS = ["4=" + "c" * 64, "7=" + "d" * 64, "8=" + "a" * 64, "9=" + "b" * 64]


def _manifest(provider: str, vtpm_pcrs=None, vtpm_security_flags=None):
    snp = dict(_SNP_BLOCK)
    if vtpm_pcrs:
        snp["vtpm_pcrs"] = vtpm_pcrs
    if vtpm_security_flags is not None:
        snp["vtpm_security_flags"] = vtpm_security_flags
    return {
        "schema_version": 1,
        "image": "chutes-cpu-tee",
        "image_version": "1.0.0",
        "provider": provider,
        "tee_type": "sev-snp",
        "snp": snp,
    }


def test_gcp_snp_manifest_without_vtpm_pcrs_rejected():
    with pytest.raises(ValueError, match="vtpm_pcrs"):
        MeasurementManifest.model_validate(_manifest("gcp"))


_PCRS = {"4": "4" * 64, "7": "7" * 64, "8": "1" * 64, "9": "2" * 64}


def test_gcp_snp_manifest_with_vtpm_pcrs_loads():
    m = MeasurementManifest.model_validate(
        _manifest(
            "gcp",
            dict(_PCRS),
            _GCP_FLAGS,
        )
    )
    assert m.snp.vtpm_pcrs == _PCRS
    assert m.snp.vtpm_security_flags == _GCP_FLAGS


def test_required_vtpm_pcr_set_constant():
    """The constant names the GCP SEV-SNP vTPM PCR set: PCR4, PCR7, PCR8 and PCR9."""
    assert manifest_module.REQUIRED_VTPM_PCRS == ("4", "7", "8", "9")


@pytest.mark.parametrize("missing", ["4", "7", "8", "9"])
def test_gcp_snp_manifest_missing_a_required_pcr_is_refused(missing):
    """A manifest without any one of PCR4, PCR7, PCR8 and PCR9 is refused."""
    pcrs = {index: value for index, value in _PCRS.items() if index != missing}
    with pytest.raises(ValueError, match=rf"missing \['{missing}'\]"):
        MeasurementManifest.model_validate(_manifest("gcp", pcrs, _GCP_FLAGS))


def test_extra_vtpm_pcr_indices_are_tolerated():
    pcrs = {**_PCRS, "14": "e" * 64}
    m = MeasurementManifest.model_validate(_manifest("gcp", pcrs, _GCP_FLAGS))
    assert m.snp.vtpm_pcrs == pcrs


def test_bare_metal_snp_manifest_needs_no_vtpm_pcrs():
    """Bare-metal SNP binds image identity in the launch measurement (direct-kernel boot)."""
    m = MeasurementManifest.model_validate(_manifest("bare-metal"))
    assert m.snp.vtpm_pcrs is None


def _generator_args(provider: str, vtpm_pcr, vtpm_security_flag=None):
    return Namespace(
        image="chutes-cpu-tee",
        image_version="1.0.0",
        provider=provider,
        tee_type="sev-snp",
        description=None,
        firmware_reference=None,
        snp_measurement="F" * 96,
        snp_policy="0x30000",
        processor_model="Genoa",
        min_tcb_bootloader=7,
        min_tcb_tee=0,
        min_tcb_snp=23,
        min_tcb_microcode=72,
        min_tcb_fmc=None,
        expected_vmpl=0,
        id_key_digest=None,
        vtpm_pcr=vtpm_pcr,
        vtpm_security_flag=vtpm_security_flag or [],
    )


def test_generator_requires_vtpm_pcr_for_gcp_snp():
    generator = _load_generator()
    with pytest.raises(ValueError, match="--vtpm-pcr"):
        generator.build_manifest(_generator_args("gcp", [], _GCP_FLAG_ARGS))


def test_generator_emits_vtpm_pcrs_for_gcp_snp():
    generator = _load_generator()
    # GCP image identity requires PCR4 (boot applications), PCR7 (Secure Boot state), PCR8
    # (grub cmdline w/ verity.roothash) and PCR9 (kernel/initrd).
    manifest = generator.build_manifest(
        _generator_args("gcp", list(_GCP_PCR_ARGS), _GCP_FLAG_ARGS)
    )
    assert manifest["snp"]["vtpm_pcrs"] == {
        "4": "C" * 64,
        "7": "D" * 64,
        "8": "A" * 64,
        "9": "B" * 64,
    }
    assert manifest["snp"]["vtpm_security_flags"] == _GCP_FLAGS
    # The emitted manifest must satisfy the model's fail-closed validation (PCR 4/7/8/9).
    MeasurementManifest.model_validate(manifest)
    # A PCR8/9-only pin is refused at both layers: the generator does not emit such a manifest
    # and chutes-attest refuses one built without it (the emitted manifest minus PCR4/PCR7).
    with pytest.raises(ValueError, match=r"missing PCR 4, 7; unknown PCR none\)"):
        generator.build_manifest(
            _generator_args("gcp", ["8=" + "a" * 64, "9=" + "b" * 64], _GCP_FLAG_ARGS)
        )
    partial = {**manifest, "snp": {**manifest["snp"]}}
    partial["snp"]["vtpm_pcrs"] = {"8": "A" * 64, "9": "B" * 64}
    with pytest.raises(ValueError, match="missing"):
        MeasurementManifest.model_validate(partial)


def test_generator_carries_the_gcp_snp_vtpm_pcr_set():
    assert _load_generator().GCP_SNP_VTPM_PCR_SET == ("4", "7", "8", "9")


@pytest.mark.parametrize(
    ("pcr_args", "missing", "unknown"),
    [
        (["8=" + "a" * 64, "9=" + "b" * 64], "4, 7", "none"),
        (["7=" + "d" * 64, "8=" + "a" * 64, "9=" + "b" * 64], "4", "none"),
        (["4=" + "c" * 64, "8=" + "a" * 64, "9=" + "b" * 64], "7", "none"),
        ([*_GCP_PCR_ARGS, "0=" + "e" * 64], "none", "0"),
        ([*_GCP_PCR_ARGS[:3], "10=" + "e" * 64], "9", "10"),
    ],
)
def test_generator_refuses_any_gcp_pcr_set_but_4_7_8_9(pcr_args, missing, unknown):
    """A PCR8/PCR9-only (or otherwise inexact) GCP SNP manifest is never emitted."""
    generator = _load_generator()
    with pytest.raises(
        ValueError, match=rf"missing PCR {missing}; unknown PCR {unknown}\)"
    ):
        generator.build_manifest(_generator_args("gcp", pcr_args, _GCP_FLAG_ARGS))


def test_generator_refuses_a_repeated_pcr_index():
    generator = _load_generator()
    with pytest.raises(ValueError, match="PCR 8 more than once"):
        generator.build_manifest(
            _generator_args("gcp", [*_GCP_PCR_ARGS, "8=" + "f" * 64], _GCP_FLAG_ARGS)
        )


@pytest.mark.parametrize(
    "min_tcb",
    [
        {"bootloader": 7, "tee": 0, "snp": 23},
        {"Bootloader": 7, "tee": 0, "snp": 23, "microcode": 72},
        {
            "bootloader": 7,
            "Bootloader": 7,
            "tee": 0,
            "snp": 23,
            "microcode": 72,
        },
        {"bootloader": "7", "tee": 0, "snp": 23, "microcode": 72},
        {"bootloader": 7.0, "tee": 0, "snp": 23, "microcode": 72},
        {"bootloader": True, "tee": 0, "snp": 23, "microcode": 72},
        {"bootloader": 7, "tee": 0, "snp": 23, "microcode": 256},
    ],
)
def test_manifest_rejects_malformed_min_tcb(min_tcb):
    manifest = _manifest("bare-metal")
    manifest["snp"]["min_tcb"] = min_tcb
    with pytest.raises(ValueError, match="min_tcb"):
        MeasurementManifest.model_validate(manifest)


@pytest.mark.parametrize("vmpl", [None, True, "0", 0.0, -1, 4])
def test_manifest_requires_actual_bounded_vmpl(vmpl):
    manifest = _manifest("bare-metal")
    if vmpl is None:
        manifest["snp"].pop("expected_vmpl")
    else:
        manifest["snp"]["expected_vmpl"] = vmpl
    with pytest.raises(ValueError, match="expected_vmpl"):
        MeasurementManifest.model_validate(manifest)


def test_generator_rejects_vtpm_pcr_on_bare_metal():
    generator = _load_generator()
    with pytest.raises(ValueError, match="GCP-only"):
        generator.build_manifest(_generator_args("bare-metal", ["8=" + "a" * 64]))


@pytest.mark.parametrize(
    "flags",
    [
        None,
        {"2": True, "3": False, "4": False},
        {"2": True, "3": False, "4": False, "5": False, "6": False},
        {"2": True, "3": False, "4": False, "5": "false"},
    ],
)
def test_gcp_manifest_requires_exact_boolean_security_flags(flags):
    manifest = _manifest(
        "gcp",
        dict(_PCRS),
        flags,
    )
    with pytest.raises(ValueError, match="vtpm_security_flags"):
        MeasurementManifest.model_validate(manifest)


def test_generator_requires_exact_security_flag_tags():
    generator = _load_generator()
    with pytest.raises(ValueError, match="vtpm-security-flag"):
        generator.build_manifest(
            _generator_args(
                "gcp",
                list(_GCP_PCR_ARGS),
                ["2=true", "3=false", "4=false"],
            )
        )


def test_key_signature_verification_uses_explicit_cosign_key(monkeypatch, tmp_path):
    manifest_path = tmp_path / "manifest.json"
    signature_path = tmp_path / "manifest.sig"
    key_path = tmp_path / "trusted.pub"
    for path in (manifest_path, signature_path, key_path):
        path.write_text("test")

    calls = []
    monkeypatch.setattr(
        manifest_module.shutil, "which", lambda name: f"/usr/bin/{name}"
    )
    monkeypatch.setattr(
        manifest_module.subprocess,
        "run",
        lambda command, **kwargs: (
            calls.append((command, kwargs))
            or SimpleNamespace(returncode=0, stdout="Verified OK", stderr="")
        ),
    )

    verify_manifest_key_signature(manifest_path, signature_path, key_path)

    assert calls[0][0] == [
        "/usr/bin/cosign",
        "verify-blob",
        "--key",
        str(key_path),
        "--signature",
        str(signature_path),
        "--insecure-ignore-tlog",
        str(manifest_path),
    ]


def test_key_signature_verification_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(
        manifest_module.shutil, "which", lambda _name: "/usr/bin/cosign"
    )
    monkeypatch.setattr(
        manifest_module.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="invalid signature",
        ),
    )
    with pytest.raises(ManifestSignatureError, match="invalid signature"):
        verify_manifest_key_signature(
            tmp_path / "manifest.json",
            tmp_path / "manifest.sig",
            tmp_path / "trusted.pub",
        )


def test_generator_emits_the_turin_five_component_min_tcb():
    """A Turin manifest carries fmc with the four family-19h components and
    chutes-attest loads it; Turin without --min-tcb-fmc and a Genoa one with it are refused.
    """
    generator = _load_generator()
    args = _generator_args("bare-metal", [])
    args.processor_model = "Turin"
    args.min_tcb_fmc = 1
    manifest = generator.build_manifest(args)
    assert manifest["snp"]["min_tcb"] == {
        "fmc": 1,
        "bootloader": 7,
        "tee": 0,
        "snp": 23,
        "microcode": 72,
    }
    assert MeasurementManifest.model_validate(manifest).snp.min_tcb["fmc"] == 1
    args.min_tcb_fmc = None
    with pytest.raises(ValueError, match="--min-tcb-fmc"):
        generator.build_manifest(args)
    genoa = _generator_args("bare-metal", [])
    genoa.min_tcb_fmc = 1
    with pytest.raises(ValueError, match="Turin-only"):
        generator.build_manifest(genoa)
