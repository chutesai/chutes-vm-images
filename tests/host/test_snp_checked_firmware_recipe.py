"""The locked, offline ``amd-sev-checked`` firmware recipe.

Both SEV-SNP firmware variants are built from edk2-stable202605 with the four patches,
applied to the in-container copy by an embedded exact-context Python applier, then the variant's
deviations; the lock is declared only from two equal signed build records. No test here runs a
container, git on a real checkout, or a firmware build: subprocesses are stubbed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[2]
FIRMWARE = REPO / "firmware"
sys.path.insert(0, str(REPO / "guest-tools/scripts"))
import reproduction_contract as contract  # noqa: E402
from builder_keys_testkit import (  # noqa: E402
    CosignKey,
    cosign_environment,
    write_registry,
)

UPSTREAM_IMAGE = (
    "ubuntu:26.04@sha256:"
    "da6fc2be547864451aa253836dd926da33623312df4a9a243e35dc877c378a78"
)
# The 1 GiB DSC edit (the gpu variant's first deviation), byte for byte.
AMD_SEV_DSC_EDIT_SHA256 = (
    "7b1d712cfb627f37bc8ca3af055d42e9ebf3a5e3f0af5949824c93cdeb341ba1"
)
EDK2_COMMIT = "b03a21a63e3bd001f52c527e5a57feddb53a690b"
# The fixed epoch and the two variants' digests. The toolchain image is read from the declared
# locks: the reproducible image of firmware/Dockerfile.edk2-toolchain, named by digest only.
DIGEST_REFERENCE = re.compile(r"chutes-guest-boot/edk2-toolchain@sha256:[0-9a-f]{64}")
CHECKED_SOURCE_DATE_EPOCH = 1778208179
CHECKED_FIRMWARE_SHA256 = {
    "cpu": "5ad8f261368a1f85110e2ce67d56b2a03962963c7c10d23dcabc8cd05a7aca55",
    "gpu": "9788c5933fdc7d9881ab13f66d7ee8aa1a1f0773ea1003553fd62971e6cfbc60",
}
SUBMODULES = [
    [
        " ",
        "e230f474b87134e8c6c85b630084c612057f253e",
        "BaseTools/Source/C/BrotliCompress/brotli",
    ],
    [" ", "bc29a21d44b01396223c152a4834e52318591770", "TcgTpmPkg/Library/TpmLib/TPM"],
    [
        "-",
        "9c87f979a7f1d3a6d786b260653d566c1d31a1c4",
        "TcgTpmPkg/Library/TpmLib/TPM/external/wolfssl",
    ],
]
SUBMODULE_STATUS = (
    " e230f474b87134e8c6c85b630084c612057f253e BaseTools/Source/C/BrotliCompress/brotli "
    "(e230f47)\n"
    " bc29a21d44b01396223c152a4834e52318591770 TcgTpmPkg/Library/TpmLib/TPM (bc29a21)\n"
    "-9c87f979a7f1d3a6d786b260653d566c1d31a1c4 TcgTpmPkg/Library/TpmLib/TPM/external/wolfssl\n"
)
TOOL_VERSIONS = {
    "gcc": "15.2.0",
    "g++": "15.2.0",
    "make": "GNU Make 4.4.1",
    "nasm": "NASM version 2.16.03",
    "iasl": "Intel ACPI Component Architecture 20250404",
    "python3": "Python 3.13.7",
    "python-is-python3": "3.13.3-1",
    "uuid-dev": "2.41-4ubuntu1",
}


def _builder():
    spec = importlib.util.spec_from_file_location(
        "firmware_build_reproducible", FIRMWARE / "build-reproducible.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def builder():
    return _builder()


def _patch_tree(root: Path, builder) -> Path:
    """A synthetic firmware/ tree holding the four patch names."""

    for name, _files in builder.AMD_SEV_CHECKED_PATCHES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"synthetic {Path(name).name}\n".encode())
    return root


def _ready_lock(builder, root: Path, variant: str = "cpu") -> dict:
    """A record-ready lock (inputs declared, digest undeclared) over the synthetic patches."""

    return {
        "schema": "chutes.firmware-build-lock.v1",
        "version": 1,
        "status": "not-declared",
        "recipe": "amd-sev-checked",
        "variant": variant,
        "dsc": "OvmfPkg/AmdSev/AmdSevX64.dsc",
        "edk2_dir": "/tmp/edk2-tdvf-build",
        "deviations": [dict(item) for item in builder.CHECKED_VARIANTS[variant]],
        "build_flags": list(builder.CHECKED_BUILD_FLAGS),
        "patches": [
            {
                "path": name,
                "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
            }
            for name, _files in builder.AMD_SEV_CHECKED_PATCHES
        ],
        "submodules": [list(entry) for entry in SUBMODULES],
        "container_image": "registry.example/edk2-toolchain@sha256:" + "c" * 64,
        "edk2_commit": EDK2_COMMIT,
        "source_date_epoch": 0,
        "tool_versions": dict(TOOL_VERSIONS),
        "records": [],
    }


def _forbidden(*args, **kwargs):
    raise AssertionError("no git, docker or build may run for a refused lock")


# --- the committed locks and the lock grammar ----------------------------------------------


def _undeclared(lock: dict) -> dict:
    """The committed lock in its undeclared form: every build-step value ``not-declared``,
    no records, no declared digest (the by-name refusals' synthetic subject)."""

    undeclared = {
        key: value
        for key, value in json.loads(json.dumps(lock)).items()
        if key != "expected_sha256"
    }
    for key in ("container_image", "edk2_commit", "source_date_epoch"):
        undeclared[key] = "not-declared"
    undeclared.update(
        submodules="not-declared",
        tool_versions="not-declared",
        status="not-declared",
        records=[],
    )
    return undeclared


@pytest.mark.parametrize("variant", ["cpu", "gpu"])
def test_the_committed_checked_locks_are_declared_from_two_records(builder, variant):
    raw = (FIRMWARE / f"reproduction-lock.amdsev-checked-{variant}.json").read_bytes()
    lock = json.loads(raw)
    assert (
        raw == (json.dumps(lock, sort_keys=True, separators=(",", ":")) + "\n").encode()
    )
    # Every build-step value is filled; the lock is declared from two equal records of distinct
    # builder keys.
    declared_keys = {"status", "expected_sha256", "records"}
    # The toolchain image, by digest: the one image both variants were
    # built in (the records below bind it through their inputs digest).
    assert DIGEST_REFERENCE.fullmatch(lock["container_image"]), lock["container_image"]
    assert {
        json.loads(
            (FIRMWARE / f"reproduction-lock.amdsev-checked-{other}.json").read_bytes()
        )["container_image"]
        for other in ("cpu", "gpu")
    } == {lock["container_image"]}
    assert {key: value for key, value in lock.items() if key not in declared_keys} == {
        "build_flags": ["-D", "SDCARD_ENABLE=FALSE"],
        "container_image": lock["container_image"],
        "deviations": [dict(item) for item in builder.CHECKED_VARIANTS[variant]],
        "dsc": "OvmfPkg/AmdSev/AmdSevX64.dsc",
        "edk2_commit": EDK2_COMMIT,
        "edk2_dir": "/tmp/edk2-tdvf-build",
        "patches": [
            {
                "path": name,
                "sha256": hashlib.sha256((FIRMWARE / name).read_bytes()).hexdigest(),
            }
            for name, _files in builder.AMD_SEV_CHECKED_PATCHES
        ],
        "recipe": "amd-sev-checked",
        "schema": "chutes.firmware-build-lock.v1",
        "source_date_epoch": CHECKED_SOURCE_DATE_EPOCH,
        "submodules": lock["submodules"],
        "tool_versions": lock["tool_versions"],
        "variant": variant,
        "version": 1,
    }
    assert lock["status"] == "declared"
    filename = builder.CHECKED_FIRMWARE_FILENAMES[variant]
    pin = (FIRMWARE / f"{filename}.sha256").read_text()
    assert lock["expected_sha256"] == CHECKED_FIRMWARE_SHA256[variant]
    assert pin == lock["expected_sha256"] + "\n"
    assert (
        hashlib.sha256((FIRMWARE / filename).read_bytes()).hexdigest()
        == lock["expected_sha256"]
    )
    # The tag's 42 recursive submodule entries: one `-` line, the update = none wolfssl.
    assert len(lock["submodules"]) == 42
    assert [entry for entry in lock["submodules"] if entry[0] == "-"] == [
        [
            "-",
            "9c87f979a7f1d3a6d786b260653d566c1d31a1c4",
            "TcgTpmPkg/Library/TpmLib/TPM/external/wolfssl",
        ]
    ]
    assert set(lock["tool_versions"]) == set(builder.CHECKED_TOOL_COMMANDS)
    assert lock["tool_versions"]["gcc"] == lock["tool_versions"]["g++"] == "15.2.0"
    records = lock["records"]
    assert len(records) == 2
    assert len({item["builder_public_key_sha256"] for item in records}) == 2
    assert records == sorted(
        records, key=lambda item: item["builder_public_key_sha256"]
    )
    for record in records:
        assert contract.validate_artifact_build_record(record, artifact="firmware")
        assert record["variant"] == variant
        assert record["inputs_sha256"] == contract.artifact_inputs_sha256(lock)
        assert record["output_sha256"] == lock["expected_sha256"]
    # The declared lock validates for --mode reproduce (its two records checked without a builder
    # registry) and refuses record and declare by name.
    assert builder.validate_lock(lock, "amd-sev-checked", mode="reproduce") is lock
    for mode in ("record", "declare"):
        with pytest.raises(ValueError, match="takes a lock without a declared digest"):
            builder.validate_lock(lock, "amd-sev-checked", mode=mode)
    # The variants' exact deviations: gpu = the upstream pair, cpu = the empty GRUB only.
    assert builder.CHECKED_VARIANTS["gpu"] == builder.AMD_SEV_DEVIATIONS
    assert builder.CHECKED_VARIANTS["cpu"] == (
        {"edit": "empty-file", "path": "OvmfPkg/AmdSev/Grub/grub.efi"},
    )
    assert builder.CHECKED_FIRMWARE_FILENAMES == {
        "cpu": "OVMF.amdsev.fd",
        "gpu": "OVMF.amdsev.1g.fd",
    }
    # The undeclared form refuses by name in every mode.
    undeclared = _undeclared(lock)
    for mode in ("reproduce", "record", "declare"):
        with pytest.raises(ValueError, match="not qualified; no build started"):
            builder.validate_lock(undeclared, "amd-sev-checked", mode=mode)


def _main_argv(lock_path: Path, tmp_path: Path, mode: str) -> list[str]:
    return [
        "--recipe",
        "amd-sev-checked",
        "--mode",
        mode,
        "--lock",
        str(lock_path),
        "--source",
        str(tmp_path),
        "--output",
        str(tmp_path / "out"),
    ]


@pytest.mark.parametrize("mode", ["reproduce", "record", "declare"])
def test_the_committed_lock_refuses_before_any_container(
    builder, tmp_path, monkeypatch, mode
):
    committed = FIRMWARE / "reproduction-lock.amdsev-checked-cpu.json"
    # The declared lock passes validation, so an ambient builder registry would be loaded and its
    # records verified through the stubbed subprocess: unset it.
    monkeypatch.delenv("CHUTES_RELEASE_BUILDER_KEYS", raising=False)
    # The undeclared lock in its undeclared form refuses by name before any git or container.
    undeclared = tmp_path / "undeclared.json"
    undeclared.write_text(json.dumps(_undeclared(json.loads(committed.read_bytes()))))
    with (
        patch.object(builder.subprocess, "check_output", _forbidden),
        patch.object(builder.subprocess, "run", _forbidden),
        pytest.raises(ValueError, match="not qualified; no build started"),
    ):
        builder.main(_main_argv(undeclared, tmp_path, mode))
    assert not (tmp_path / "out").exists()
    # The committed, declared lock: record and declare refuse by name
    # before any container; reproduce validates it and goes on to the checkout check only.
    if mode in ("record", "declare"):
        with (
            patch.object(builder.subprocess, "check_output", _forbidden),
            patch.object(builder.subprocess, "run", _forbidden),
            pytest.raises(ValueError, match="takes a lock without a declared digest"),
        ):
            builder.main(_main_argv(committed, tmp_path, mode))
    else:
        calls = []

        class _Stop(Exception):
            pass

        def first_call(argv, *args, **kwargs):
            calls.append(argv)
            raise _Stop

        with (
            patch.object(builder.subprocess, "check_output", first_call),
            patch.object(builder.subprocess, "run", _forbidden),
            pytest.raises(_Stop),
        ):
            builder.main(_main_argv(committed, tmp_path, mode))
        assert calls == [["git", "-C", str(tmp_path.resolve()), "rev-parse", "HEAD"]]
    assert not (tmp_path / "out").exists()


def test_a_record_ready_lock_validates(builder, tmp_path):
    root = _patch_tree(tmp_path, builder)
    for variant in ("cpu", "gpu"):
        lock = _ready_lock(builder, root, variant)
        assert (
            builder.validate_lock(
                lock, "amd-sev-checked", mode="record", patch_root=root
            )
            is lock
        )
        with pytest.raises(ValueError, match="no declared digest"):
            builder.validate_lock(lock, "amd-sev-checked", patch_root=root)


def _mutated(lock, key, value):
    changed = json.loads(json.dumps(lock))
    if value is KeyError:
        changed.pop(key)
    else:
        changed[key] = value
    return changed


def test_each_patch_list_defect_refuses(builder, tmp_path):
    root = _patch_tree(tmp_path, builder)
    lock = _ready_lock(builder, root)
    patches = lock["patches"]
    cases = (
        (patches[:3], "missing"),
        (
            patches
            + [{"path": "patches/amd-sev-checked/0005-x.patch", "sha256": "0" * 64}],
            "extra",
        ),
        ([patches[1], patches[0], *patches[2:]], "reordered"),
        (
            [dict(patches[0], sha256="0" * 64), *patches[1:]],
            "differs from its locked sha256",
        ),
        ([dict(patches[0], extra=1), *patches[1:]], r"\[\{path, sha256\}\]"),
    )
    for value, message in cases:
        with pytest.raises(ValueError, match=message):
            builder.validate_lock(
                _mutated(lock, "patches", value),
                "amd-sev-checked",
                mode="record",
                patch_root=root,
            )
    # An absent patch file refuses by name.
    (root / patches[2]["path"]).unlink()
    with pytest.raises(ValueError, match="missing or not a regular file"):
        builder.validate_lock(lock, "amd-sev-checked", mode="record", patch_root=root)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("variant", "tdx", "variant must be cpu or gpu"),
        ("deviations", [], "exactly the cpu variant's deviations"),
        ("dsc", "OvmfPkg/OvmfPkgX64.dsc", "must build OvmfPkg/AmdSev/AmdSevX64.dsc"),
        ("edk2_dir", "/edk2", "must build in /tmp/edk2-tdvf-build"),
        ("recipe", "amd-sev", "not an amd-sev-checked recipe lock"),
        ("container_image", "ubuntu:26.04", "exact container digest"),
        ("edk2_commit", "edk2-stable202605", "exact container digest"),
        ("source_date_epoch", -1, "non-negative"),
        ("tool_versions", {"gcc": "15.2.0"}, "version of every toolchain tool"),
        ("submodules", [["+", "0" * 40, "x"]], "triples with state"),
        ("submodules", [], "must be a list"),
        ("submodules", "not-declared", "submodules not-declared"),
        ("container_image", "not-declared", "container_image not-declared"),
        ("records", KeyError, "not qualified"),
        ("status", "inputs-declared", "not qualified"),
        # A lock without the locked build flags refuses.
        ("build_flags", KeyError, "not qualified"),
        ("build_flags", [], "exactly the recipe's build flags"),
        (
            "build_flags",
            ["-D", "SDCARD_ENABLE=TRUE"],
            "exactly the recipe's build flags",
        ),
        (
            "build_flags",
            ["-D", "SDCARD_ENABLE=FALSE", "-D", "TPM2_ENABLE=TRUE"],
            "exactly the recipe's build flags",
        ),
    ],
)
def test_the_checked_lock_grammar(builder, tmp_path, key, value, message):
    root = _patch_tree(tmp_path, builder)
    lock = _ready_lock(builder, root)
    with pytest.raises(ValueError, match=message):
        builder.validate_lock(
            _mutated(lock, key, value),
            "amd-sev-checked",
            mode="record",
            patch_root=root,
        )


def test_the_gpu_variant_needs_exactly_its_two_deviations(builder, tmp_path):
    root = _patch_tree(tmp_path, builder)
    gpu = _ready_lock(builder, root, "gpu")
    for wrong in (
        [gpu["deviations"][1]],
        [gpu["deviations"][0]],
        gpu["deviations"][::-1],
    ):
        with pytest.raises(ValueError, match="exactly the gpu variant's deviations"):
            builder.validate_lock(
                dict(gpu, deviations=wrong),
                "amd-sev-checked",
                mode="record",
                patch_root=root,
            )
    cpu = _ready_lock(builder, root, "cpu")
    with pytest.raises(ValueError, match="exactly the cpu variant's deviations"):
        builder.validate_lock(
            dict(cpu, deviations=gpu["deviations"]),
            "amd-sev-checked",
            mode="record",
            patch_root=root,
        )


# --- the locked build flags ---------------------------------------------------------------------


def test_both_checked_variants_build_without_the_sd_card_stack(builder, tmp_path):
    # The build line, the in-build fw_cfg scan and both committed locks carry the flag.
    assert builder.CHECKED_BUILD_FLAGS == ("-D", "SDCARD_ENABLE=FALSE")
    for variant in ("cpu", "gpu"):
        lines = builder.amd_sev_checked_recipe(variant).splitlines()
        build = next(line for line in lines if line.startswith("build -p "))
        scan = next(line for line in lines if "/chutes/scan-fwcfg-names.py" in line)
        assert " -n 1 -D SDCARD_ENABLE=FALSE -y " in build
        assert " -D SDCARD_ENABLE=FALSE || exit " in scan
        committed = json.loads(
            (FIRMWARE / f"reproduction-lock.amdsev-checked-{variant}.json").read_bytes()
        )
        assert committed["build_flags"] == ["-D", "SDCARD_ENABLE=FALSE"]
    # The flags are build-record inputs: the lock's canonical inputs digest covers them.
    root = _patch_tree(tmp_path, builder)
    lock = _ready_lock(builder, root)
    other = dict(lock, build_flags=["-D", "SDCARD_ENABLE=TRUE"])
    assert contract.artifact_inputs_sha256(lock) != contract.artifact_inputs_sha256(
        other
    )


def test_the_checked_build_flags_never_enable_tpm2(builder, tmp_path):
    # PlatformPei's opt/org.tianocode/sp800155evt/<n> HOBs stay unconsumed only while Tcg2Dxe is not
    # built, i.e. while no build flag of the recipe sets TPM2_ENABLE.
    assert not [flag for flag in builder.CHECKED_BUILD_FLAGS if "TPM2_ENABLE" in flag]
    for variant in ("cpu", "gpu"):
        assert "TPM2_ENABLE" not in builder.amd_sev_checked_recipe(variant)
        assert (
            "TPM2_ENABLE"
            not in (
                FIRMWARE / f"reproduction-lock.amdsev-checked-{variant}.json"
            ).read_text()
        )
    root = _patch_tree(tmp_path, builder)
    lock = _ready_lock(builder, root)
    with pytest.raises(ValueError, match="exactly the recipe's build flags"):
        builder.validate_lock(
            dict(lock, build_flags=[*lock["build_flags"], "-D", "TPM2_ENABLE=TRUE"]),
            "amd-sev-checked",
            mode="record",
            patch_root=root,
        )


# --- the container command and the in-container script -------------------------------------


def test_the_checked_command_is_offline_readonly_and_carries_the_patch_plan(
    builder, tmp_path
):
    root = _patch_tree(tmp_path, builder)
    lock = _ready_lock(builder, root, "gpu")
    source, scratch = tmp_path / "edk2", tmp_path / "out"
    argv = builder.build_command(lock, "amd-sev-checked", source, scratch)
    assert argv[:5] == ["docker", "run", "--rm", "--pull=never", "--network=none"]
    assert argv[argv.index("--tmpfs") + 1] == "/tmp:exec"
    mounts = [argv[i + 1] for i, token in enumerate(argv) if token == "--mount"]
    assert mounts[:2] == [
        f"type=bind,src={source},dst=/input,readonly",
        f"type=bind,src={scratch},dst=/output",
    ]
    # Every other mount is a read-only input of the applier and the two in-build checks.
    assert mounts[2:] == [
        f"type=bind,src={host},dst={target},readonly"
        for target, host in builder.CHECKED_MOUNTS
    ]
    assert {target for target, _host in builder.CHECKED_MOUNTS} == {
        "/chutes/patches",
        "/chutes/platform_guard_vectors.py",
        "/chutes/scan-fwcfg-names.py",
        "/chutes/amd-sev-checked-fwcfg-names.json",
        "/chutes/snp_platform_transcript_vectors_v1.json",
    }
    envs = [argv[i + 1] for i, token in enumerate(argv) if token == "--env"]
    assert "CHUTES_PATCH_DIR=/chutes/patches" in envs
    plan = json.loads(
        next(env for env in envs if env.startswith("CHUTES_PATCH_PLAN=")).split("=", 1)[
            1
        ]
    )
    assert plan == [
        {
            "name": Path(name).name,
            "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
            "files": list(files),
        }
        for name, files in builder.AMD_SEV_CHECKED_PATCHES
    ]
    assert argv[-4:-1] == [lock["container_image"], "bash", "-c"]
    assert argv[-1] == builder.amd_sev_checked_recipe("gpu")


@pytest.mark.parametrize("variant", ["cpu", "gpu"])
def test_the_checked_script_applies_patches_before_deviations_and_checks_before_publishing(
    builder, variant
):
    script = builder.amd_sev_checked_recipe(variant)
    lines = script.splitlines()
    assert lines[0] == "set -euo pipefail"
    copy = lines.index("cp -a /input/. /tmp/edk2-tdvf-build")
    enter = lines.index("cd /tmp/edk2-tdvf-build")
    heredocs = [i for i, line in enumerate(lines) if line == "python3 - <<'PY'"]
    applier = heredocs[0]
    grub = lines.index(": > OvmfPkg/AmdSev/Grub/grub.efi")
    pin = lines.index(builder.BOOT_RESTRICT_PCD_CHECK)
    build = next(i for i, line in enumerate(lines) if line.startswith("build -p "))
    vectors = next(
        i for i, line in enumerate(lines) if "/chutes/platform_guard_vectors.py" in line
    )
    scan = next(
        i for i, line in enumerate(lines) if "/chutes/scan-fwcfg-names.py" in line
    )
    publish = lines.index("cp Build/AmdSev/RELEASE_GCC/FV/OVMF.fd /output/OVMF.fd")
    assert (
        copy
        < enter
        < applier
        < grub
        < pin
        < build
        < vectors
        < scan
        < publish
        == len(lines) - 1
    )
    assert lines[pin].endswith(f"|| exit {builder.BOOT_RESTRICT_EXIT}")
    assert "PcdBootRestrictToFirmware[|]TRUE" in lines[pin]
    assert lines[build] == (
        "build -p OvmfPkg/AmdSev/AmdSevX64.dsc -a X64 -t GCC -b RELEASE -n 1 "
        "-D SDCARD_ENABLE=FALSE -y /output/build-report.txt -Y LIBRARY"
    )
    assert lines[vectors].endswith(f"|| exit {builder.GUARD_VECTORS_EXIT}")
    assert (
        "--core OvmfPkg/Library/ChutesPlatformTableGuardLib/ChutesPlatformTableGuardCore.c"
        in (lines[vectors])
    )
    assert "--cc gcc" in lines[vectors]
    assert lines[scan].endswith(f"|| exit {builder.FWCFG_SCAN_EXIT}")
    assert (
        "report --edk2 /tmp/edk2-tdvf-build --report /output/build-report.txt"
        in lines[scan]
    )
    # The scan reads the DSC under the same locked build flags as the build.
    assert (
        "--names /chutes/amd-sev-checked-fwcfg-names.json -D SDCARD_ENABLE=FALSE "
        in lines[scan]
    )
    if variant == "gpu":
        # The 1G-page DSC edit runs on the patched copy, after the applier.
        assert len(heredocs) == 2 and applier < heredocs[1] < grub
        assert builder._AMD_SEV_DSC_EDIT in script
    else:
        assert len(heredocs) == 1 and "PcdUse1GPageTable" not in script
    # The applier is the embedded Python, never patch(1); the input is only copied.
    assert builder._PATCH_APPLIER in script
    shell = [
        line
        for line in script.split("PY\n")[-1].splitlines()
        if not line.startswith("python3 /chutes/")
    ]
    for line in shell + lines[:applier]:
        assert not re.match(r"\s*(patch|git apply|quilt)\b", line), line
    assert [line for line in lines if "/input" in line] == [lines[copy]]
    for forbidden in (
        "apt-get",
        "git clone",
        "git fetch",
        "curl",
        "wget",
        "pip install",
    ):
        assert forbidden not in script, forbidden
    assert "import subprocess" not in builder._PATCH_APPLIER


def test_the_dsc_edit_is_pinned_and_only_the_checked_recipe_has_a_command(
    builder, tmp_path
):
    assert (
        hashlib.sha256(builder._AMD_SEV_DSC_EDIT.encode()).hexdigest()
        == AMD_SEV_DSC_EDIT_SHA256
    )
    assert builder.RECIPES == ("amd-sev-checked",)
    lock = _ready_lock(builder, _patch_tree(tmp_path, builder))
    with pytest.raises(ValueError, match="unknown firmware recipe 'intel-tdx'"):
        builder.build_command(lock, "intel-tdx", tmp_path / "s", tmp_path / "o")
    with pytest.raises(ValueError, match="unknown firmware recipe 'intel-tdx'"):
        builder.validate_lock(lock, "intel-tdx")


# --- the embedded exact-context applier ----------------------------------------------------


def _crlf(lines: list[str]) -> bytes:
    return "".join(line + "\r\n" for line in lines).encode()


def _diff(tmp_path: Path, path: str, old: bytes | None, new: bytes) -> bytes:
    a, b = tmp_path / "diff-a", tmp_path / "diff-b"
    if old is None:
        a = Path("/dev/null")
    else:
        a.write_bytes(old)
    b.write_bytes(new)
    labels = [
        "--label",
        "/dev/null" if old is None else f"a/{path}",
        "--label",
        f"b/{path}",
    ]
    run = subprocess.run(
        ["diff", "-u", "-p", *labels, str(a), str(b)], capture_output=True
    )
    assert run.returncode == 1, run.stderr
    return run.stdout


ORIGINAL = [f"line {index}" for index in range(1, 30)]


def _apply(builder, tree: Path, patches: Path, plan: list[dict]):
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "CHUTES_PATCH_DIR": str(patches),
        "CHUTES_PATCH_PLAN": json.dumps(plan),
    }
    return subprocess.run(
        [sys.executable, "-"],
        input=builder._PATCH_APPLIER,
        text=True,
        cwd=tree,
        env=env,
        capture_output=True,
    )


def _applier_case(tmp_path: Path, *, files=("Pkg/A.c",), new_file=None):
    tree, patches = tmp_path / "tree", tmp_path / "patches"
    patches.mkdir(parents=True)
    target = tree / "Pkg/A.c"
    target.parent.mkdir(parents=True)
    target.write_bytes(_crlf(ORIGINAL))
    changed = list(ORIGINAL)
    changed[4] = "line 5 changed"
    changed.insert(20, "inserted after line 20")
    text = _diff(tmp_path, "Pkg/A.c", _crlf(ORIGINAL), _crlf(changed))
    if new_file is not None:
        text += _diff(tmp_path, new_file, None, _crlf(["new one", "new two"]))
    patch_path = patches / "0001-x.patch"
    patch_path.write_bytes(b"Subject: a change\n\n" + text)
    plan = [
        {
            "name": "0001-x.patch",
            "sha256": hashlib.sha256(patch_path.read_bytes()).hexdigest(),
            "files": list(files),
        }
    ]
    return tree, patches, plan, changed


def test_the_applier_applies_exact_crlf_hunks_and_creates_named_files(
    builder, tmp_path
):
    tree, patches, plan, changed = _applier_case(
        tmp_path, files=("Pkg/A.c", "Pkg/New/B.c"), new_file="Pkg/New/B.c"
    )
    run = _apply(builder, tree, patches, plan)
    assert run.returncode == 0, run.stderr
    assert (tree / "Pkg/A.c").read_bytes() == _crlf(changed)
    assert (tree / "Pkg/New/B.c").read_bytes() == _crlf(["new one", "new two"])


def test_the_applier_refuses_fuzz_offsets_foreign_paths_and_tampering(
    builder, tmp_path
):
    # Fuzz: a context line of the target differs.
    tree, patches, plan, _ = _applier_case(tmp_path / "fuzz")
    lines = list(ORIGINAL)
    lines[6] = "line 7 drifted"
    (tree / "Pkg/A.c").write_bytes(_crlf(lines))
    run = _apply(builder, tree, patches, plan)
    assert run.returncode != 0 and "does not match exactly" in run.stderr
    assert (tree / "Pkg/A.c").read_bytes() == _crlf(lines)
    # Offset: the same text one line further down (GNU patch would apply it with an offset).
    tree, patches, plan, _ = _applier_case(tmp_path / "offset")
    (tree / "Pkg/A.c").write_bytes(_crlf(["prologue", *ORIGINAL]))
    run = _apply(builder, tree, patches, plan)
    assert run.returncode != 0 and "does not match exactly" in run.stderr
    # A line-ending change is a context mismatch too (exact bytes, CRLF kept).
    tree, patches, plan, _ = _applier_case(tmp_path / "eol")
    (tree / "Pkg/A.c").write_bytes("".join(f"{line}\n" for line in ORIGINAL).encode())
    run = _apply(builder, tree, patches, plan)
    assert run.returncode != 0 and "does not match exactly" in run.stderr
    # A path outside the patch's named set.
    tree, patches, plan, _ = _applier_case(tmp_path / "foreign", files=("Pkg/Other.c",))
    run = _apply(builder, tree, patches, plan)
    assert run.returncode != 0 and "outside its named paths" in run.stderr
    # A new file outside the named set.
    tree, patches, plan, _ = _applier_case(
        tmp_path / "newfile", files=("Pkg/A.c",), new_file="Pkg/New/B.c"
    )
    run = _apply(builder, tree, patches, plan)
    assert run.returncode != 0 and "outside its named paths" in run.stderr
    assert not (tree / "Pkg/New/B.c").exists()
    # A new file that already exists.
    tree, patches, plan, _ = _applier_case(
        tmp_path / "exists", files=("Pkg/A.c", "Pkg/New/B.c"), new_file="Pkg/New/B.c"
    )
    (tree / "Pkg/New").mkdir()
    (tree / "Pkg/New/B.c").write_bytes(b"x")
    run = _apply(builder, tree, patches, plan)
    assert run.returncode != 0 and "creates the existing" in run.stderr
    # A patch whose bytes differ from the plan's locked digest.
    tree, patches, plan, _ = _applier_case(tmp_path / "digest")
    plan[0]["sha256"] = "0" * 64
    run = _apply(builder, tree, patches, plan)
    assert run.returncode != 0 and "differs from its locked sha256" in run.stderr
    # A malformed hunk and an unsafe path.
    tree, patches, plan, _ = _applier_case(tmp_path / "unsafe")
    data = (patches / "0001-x.patch").read_bytes().replace(b"b/Pkg/A.c", b"b/../A.c", 1)
    (patches / "0001-x.patch").write_bytes(data)
    plan[0]["sha256"] = hashlib.sha256(data).hexdigest()
    run = _apply(builder, tree, patches, plan)
    assert run.returncode != 0 and "unsafe path" in run.stderr


# --- main(): record, declare and reproduce with every subprocess stubbed -------------------


class _Stub:
    """Fake git and docker; cosign (record signing) runs for real."""

    def __init__(
        self, *, firmware: bytes = b"OVMF" * 1024, status=SUBMODULE_STATUS, exit_code=0
    ):
        self.firmware = firmware
        self.status = status
        self.exit_code = exit_code
        self.docker_runs: list[list[str]] = []
        self._real_run = subprocess.run
        self._real_check_output = subprocess.check_output

    def check_output(self, argv, **kwargs):
        if argv[0] == "git":
            if argv[3:] == ["rev-parse", "HEAD"]:
                return EDK2_COMMIT + "\n"
            if argv[3] == "status":
                return ""
            if argv[3:] == ["submodule", "status", "--recursive"]:
                return self.status
        if argv[0] == "docker":
            command = argv[6:]
            for tool, expected in TOOL_VERSIONS.items():
                if command == _builder().CHECKED_TOOL_COMMANDS[tool]:
                    return expected + "\n"
        return self._real_check_output(argv, **kwargs)

    def run(self, argv, **kwargs):
        if argv[0] != "docker":
            return self._real_run(argv, **kwargs)
        self.docker_runs.append(list(argv))
        if self.exit_code:
            raise subprocess.CalledProcessError(self.exit_code, argv)
        output = next(
            token.split(",")[1].removeprefix("src=")
            for token in argv
            if token.endswith(",dst=/output")
        )
        Path(output, "OVMF.fd").write_bytes(self.firmware)
        Path(output, "build-report.txt").write_text(
            "Module INF Path: OvmfPkg/X/X.inf\n"
        )
        return subprocess.CompletedProcess(argv, 0)


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    directory = tmp_path_factory.mktemp("firmware-builders")
    return {name: CosignKey(directory, name) for name in ("alpha", "beta")}


@pytest.fixture
def checked_tree(builder, tmp_path, monkeypatch):
    """The module pointed at a synthetic firmware/ tree with every mounted input present."""

    root = _patch_tree(tmp_path / "firmware", builder)
    mounts = []
    for target, _host in builder.CHECKED_MOUNTS:
        host = tmp_path / "inputs" / target.removeprefix("/chutes/")
        if target == "/chutes/patches":
            host = root / "patches/amd-sev-checked"
        else:
            host.parent.mkdir(parents=True, exist_ok=True)
            host.write_text("input\n")
        mounts.append((target, host))
    monkeypatch.setattr(builder, "FIRMWARE_DIR", root)
    monkeypatch.setattr(builder, "CHECKED_MOUNTS", tuple(mounts))
    monkeypatch.setenv("PATH", cosign_environment()["PATH"])
    monkeypatch.setenv("COSIGN_PASSWORD", "")
    monkeypatch.delenv(contract.BUILDER_KEYS_ENV, raising=False)
    return root


def _record(builder, lock_path: Path, tmp_path: Path, key, out: str, stub: _Stub):
    with (
        patch.object(builder.subprocess, "check_output", stub.check_output),
        patch.object(builder.subprocess, "run", stub.run),
    ):
        builder.main(
            [
                "--recipe",
                "amd-sev-checked",
                "--mode",
                "record",
                "--lock",
                str(lock_path),
                "--source",
                str(tmp_path / "edk2"),
                "--output",
                str(tmp_path / out),
                "--signing-key",
                str(key.private),
                "--builder-public-key",
                str(key.public),
            ]
        )
    return tmp_path / out


def test_record_writes_only_its_output_directory_and_a_signed_record(
    builder, checked_tree, tmp_path, keys
):
    (tmp_path / "edk2").mkdir()
    lock = _ready_lock(builder, checked_tree)
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock))
    before = sorted(str(path) for path in checked_tree.rglob("*"))
    stub = _Stub()
    out = _record(builder, lock_path, tmp_path, keys["alpha"], "record-a", stub)
    assert sorted(item.name for item in out.iterdir()) == [
        "OVMF.amdsev.fd",
        "build-report.txt",
        "firmware-build-record.json",
    ]
    assert (out / "OVMF.amdsev.fd").read_bytes() == stub.firmware
    record = contract.load_document(out / "firmware-build-record.json")
    contract.validate_artifact_build_record(record, artifact="firmware")
    assert record["variant"] == "cpu"
    assert record["inputs_sha256"] == contract.artifact_inputs_sha256(lock)
    assert record["output_sha256"] == hashlib.sha256(stub.firmware).hexdigest()
    assert record["builder_public_key_sha256"] == keys["alpha"].spki_sha256
    contract.verify_record_signature(
        contract.unsigned_artifact_record(record),
        record["signature"],
        keys["alpha"].pem,
    )
    # One offline build container; nothing else written in firmware/ or the lock.
    (argv,) = stub.docker_runs
    assert argv[:5] == ["docker", "run", "--rm", "--pull=never", "--network=none"]
    assert sorted(str(path) for path in checked_tree.rglob("*")) == before
    assert json.loads(lock_path.read_text()) == lock
    # record mode without the builder's keys refuses before any container.
    with (
        patch.object(builder.subprocess, "check_output", _forbidden),
        patch.object(builder.subprocess, "run", _forbidden),
        pytest.raises(ValueError, match="--signing-key and --builder-public-key"),
    ):
        builder.main(
            [
                "--recipe",
                "amd-sev-checked",
                "--mode",
                "record",
                "--lock",
                str(lock_path),
                "--source",
                str(tmp_path / "edk2"),
                "--output",
                str(tmp_path / "record-x"),
            ]
        )


def test_declare_then_reproduce_enforces_the_declared_digest(
    builder, checked_tree, tmp_path, keys
):
    (tmp_path / "edk2").mkdir()
    lock = _ready_lock(builder, checked_tree, "gpu")
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock))
    stub = _Stub()
    a = _record(builder, lock_path, tmp_path, keys["alpha"], "record-a", stub)
    b = _record(builder, lock_path, tmp_path, keys["beta"], "record-b", stub)
    registry = write_registry(
        tmp_path / "builders.json", [("alpha", keys["alpha"]), ("beta", keys["beta"])]
    )
    declared_path = tmp_path / "declared.json"
    with (
        patch.object(builder.subprocess, "check_output", _forbidden),
        patch.object(
            builder.subprocess,
            "run",
            lambda argv, **kwargs: (
                _forbidden() if argv[0] == "docker" else stub._real_run(argv, **kwargs)
            ),
        ),
    ):
        builder.main(
            [
                "--recipe",
                "amd-sev-checked",
                "--mode",
                "declare",
                "--lock",
                str(lock_path),
                "--record",
                str(a / "firmware-build-record.json"),
                "--record",
                str(b / "firmware-build-record.json"),
                "--builder-keys",
                str(registry),
                "--output",
                str(declared_path),
            ]
        )
    declared = json.loads(declared_path.read_bytes())
    assert declared["status"] == "declared"
    assert declared["expected_sha256"] == hashlib.sha256(stub.firmware).hexdigest()
    assert len(declared["records"]) == 2
    assert builder.validate_lock(declared, "amd-sev-checked") is not None
    # Reproduce: the same bytes pass and publish the firmware (no record); other bytes refuse.
    with (
        patch.object(builder.subprocess, "check_output", stub.check_output),
        patch.object(builder.subprocess, "run", stub.run),
    ):
        builder.main(
            [
                "--recipe",
                "amd-sev-checked",
                "--lock",
                str(declared_path),
                "--source",
                str(tmp_path / "edk2"),
                "--output",
                str(tmp_path / "reproduced"),
                "--builder-keys",
                str(registry),
            ]
        )
    assert sorted(item.name for item in (tmp_path / "reproduced").iterdir()) == [
        "OVMF.amdsev.1g.fd",
        "build-report.txt",
    ]
    other = _Stub(firmware=b"tampered")
    with (
        patch.object(builder.subprocess, "check_output", other.check_output),
        patch.object(builder.subprocess, "run", other.run),
        pytest.raises(ValueError, match="it is not reproduced"),
    ):
        builder.main(
            [
                "--recipe",
                "amd-sev-checked",
                "--lock",
                str(declared_path),
                "--source",
                str(tmp_path / "edk2"),
                "--output",
                str(tmp_path / "differs"),
            ]
        )
    assert not (tmp_path / "differs").exists()
    # A declared lock is not re-recorded, and a single record never declares.
    with pytest.raises(ValueError, match="without a declared digest or build records"):
        builder.validate_lock(declared, "amd-sev-checked", mode="record")
    with (
        patch.object(builder.subprocess, "check_output", _forbidden),
        pytest.raises(ValueError, match="exactly two build records"),
    ):
        builder.main(
            [
                "--recipe",
                "amd-sev-checked",
                "--mode",
                "declare",
                "--lock",
                str(lock_path),
                "--record",
                str(a / "firmware-build-record.json"),
                "--builder-keys",
                str(registry),
                "--output",
                str(tmp_path / "declared-1.json"),
            ]
        )


@pytest.mark.parametrize(
    ("exit_code", "message"),
    [
        (41, "guard core disagrees with the transcript vectors; no record written"),
        (42, "fw_cfg item outside the committed list"),
        (43, r"does not set PcdBootRestrictToFirmware\|TRUE exactly once"),
    ],
)
def test_a_failed_in_build_check_refuses_by_name_with_no_record(
    builder, checked_tree, tmp_path, keys, exit_code, message
):
    (tmp_path / "edk2").mkdir()
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(_ready_lock(builder, checked_tree)))
    stub = _Stub(exit_code=exit_code)
    with pytest.raises(ValueError, match=message):
        _record(builder, lock_path, tmp_path, keys["alpha"], "record-a", stub)
    assert not (tmp_path / "record-a").exists()
    assert not list(tmp_path.glob("firmware-reproduction-*"))


def test_a_missing_mounted_input_refuses_before_any_container(
    builder, checked_tree, tmp_path, keys
):
    (tmp_path / "edk2").mkdir()
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(_ready_lock(builder, checked_tree)))
    vectors = dict(builder.CHECKED_MOUNTS)[
        "/chutes/snp_platform_transcript_vectors_v1.json"
    ]
    vectors.unlink()
    with (
        patch.object(builder.subprocess, "check_output", _forbidden),
        patch.object(builder.subprocess, "run", _forbidden),
        pytest.raises(ValueError, match="is missing; no build started"),
    ):
        builder.main(
            [
                "--recipe",
                "amd-sev-checked",
                "--mode",
                "record",
                "--lock",
                str(lock_path),
                "--source",
                str(tmp_path / "edk2"),
                "--output",
                str(tmp_path / "record-a"),
                "--signing-key",
                str(keys["alpha"].private),
                "--builder-public-key",
                str(keys["alpha"].public),
            ]
        )


# --- the exact submodule list ----------------------------------------------------


def _status_variants():
    lines = SUBMODULE_STATUS.splitlines()
    yield "plus", "+" + lines[0][1:], "checked out at another commit"
    yield "conflict", "U" + lines[1][1:], "merge conflicts"
    yield "unexpected-minus", "-" + lines[0][1:], "changed"
    yield "changed-commit", lines[0].replace("e230f474", "0230f474"), "changed"
    yield "extra", lines[0] + "\n" + " " + "1" * 40 + " Extra/Module (1111111)", "extra"
    yield "missing", None, "missing"


@pytest.mark.parametrize(("label", "first", "message"), list(_status_variants()))
def test_the_submodule_status_must_equal_the_locked_list(
    builder, checked_tree, tmp_path, keys, label, first, message
):
    lines = SUBMODULE_STATUS.splitlines()
    if first is None:
        status = "\n".join(lines[1:]) + "\n"
    else:
        status = "\n".join([first, *lines[1:]]) + "\n"
    (tmp_path / "edk2").mkdir()
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(_ready_lock(builder, checked_tree)))
    stub = _Stub(status=status)
    with (
        patch.object(builder.subprocess, "check_output", stub.check_output),
        patch.object(builder.subprocess, "run", _forbidden),
        pytest.raises(ValueError, match=message),
    ):
        builder.main(
            [
                "--recipe",
                "amd-sev-checked",
                "--mode",
                "record",
                "--lock",
                str(lock_path),
                "--source",
                str(tmp_path / "edk2"),
                "--output",
                str(tmp_path / f"record-{label}"),
                "--signing-key",
                str(keys["alpha"].private),
                "--builder-public-key",
                str(keys["alpha"].public),
            ]
        )


def test_the_exact_listing_with_the_update_none_submodule_passes(builder):
    builder.check_checked_submodules(SUBMODULE_STATUS, SUBMODULES)
    assert builder.parse_submodule_status(SUBMODULE_STATUS) == SUBMODULES
    with pytest.raises(ValueError, match="unparseable"):
        builder.parse_submodule_status("garbage line\n")


def test_the_recipe_defaults_to_amd_sev_checked(builder, checked_tree, tmp_path):
    """Without --recipe, main() runs the amd-sev-checked recipe: a lock with no declared digest
    refuses reproduce before git or docker runs."""

    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(_ready_lock(builder, checked_tree)))
    with (
        patch.object(builder.subprocess, "check_output", _forbidden),
        patch.object(builder.subprocess, "run", _forbidden),
        pytest.raises(ValueError, match="has no declared digest"),
    ):
        builder.main(
            [
                "--lock",
                str(lock_path),
                "--source",
                str(tmp_path / "edk2"),
                "--output",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()


# --- build-firmware.sh and the toolchain image -----------------------------------------------


def test_build_firmware_routes_amd_sev_checked_without_apt_get(tmp_path):
    text = (FIRMWARE / "build-firmware.sh").read_text()
    branch = re.search(
        r'^if \[\[ "\$\{1:-\}" == "--amd-sev-checked" \]\]; then\n(?P<body>.*?)^fi$',
        text,
        re.M | re.S,
    )
    assert branch is not None
    for forbidden in ("apt-get", "sudo", "git ", "curl", "wget"):
        assert forbidden not in text, forbidden
    fake = tmp_path / "bin"
    fake.mkdir()
    record = tmp_path / "argv.json"
    (fake / "python3").write_text(
        "#!/bin/sh\n"
        f'exec "{sys.executable}" -c "import json,sys; '
        f"json.dump(sys.argv[1:], open('{record}', 'w'))\" \"$@\"\n"
    )
    for tool in ("sudo", "apt-get", "git", "docker"):
        (fake / tool).write_text(f"#!/bin/sh\necho unexpected {tool} >&2\nexit 97\n")
    for path in fake.iterdir():
        path.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{fake}:{os.environ.get('PATH', '')}",
        "EDK2_DIR": str(tmp_path / "edk2"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for name in ("CHUTES_FIRMWARE_BUILD_LOCK_AMDSEV_CHECKED", "CHUTES_FIRMWARE_OUTPUT"):
        env.pop(name, None)
    for variant in ("cpu", "gpu"):
        result = subprocess.run(
            [
                "bash",
                str(FIRMWARE / "build-firmware.sh"),
                "--amd-sev-checked",
                variant,
                "--mode",
                "record",
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(record.read_text()) == [
            str(FIRMWARE / "build-reproducible.py"),
            "--recipe",
            "amd-sev-checked",
            "--lock",
            str(FIRMWARE / f"reproduction-lock.amdsev-checked-{variant}.json"),
            "--source",
            str(tmp_path / "edk2"),
            "--output",
            str(FIRMWARE / f"amd-sev-checked-{variant}.out"),
            "--mode",
            "record",
        ]
    refused = subprocess.run(
        ["bash", str(FIRMWARE / "build-firmware.sh"), "--amd-sev-checked", "tdx"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 1 and "variant: cpu or gpu" in refused.stdout
    # Any other first argument, or none, runs nothing: usage or an unknown-argument refusal.
    record.unlink()
    for argv, code, message in (
        ([], 1, "Usage: "),
        (["--help"], 0, "Usage: "),
        (["--tdx"], 1, "Unknown argument: --tdx"),
    ):
        result = subprocess.run(
            ["bash", str(FIRMWARE / "build-firmware.sh"), *argv],
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == code, (argv, result.stdout, result.stderr)
        assert message in result.stdout, argv
        assert "unexpected" not in result.stderr
    assert not record.exists()


def test_the_toolchain_dockerfile_is_digest_pinned_and_snapshot_only():
    text = (FIRMWARE / "Dockerfile.edk2-toolchain").read_text()
    froms = [line for line in text.splitlines() if line.startswith("FROM ")]
    assert froms == [f"FROM {UPSTREAM_IMAGE}"]
    # Both checked variants are built in the one image derived from that base, named by digest in
    # their locks and records.
    images = set()
    for variant, filename in (("cpu", "OVMF.amdsev.fd"), ("gpu", "OVMF.amdsev.1g.fd")):
        provenance = json.loads((FIRMWARE / f"{filename}.provenance.json").read_bytes())
        lock = json.loads(
            (FIRMWARE / f"reproduction-lock.amdsev-checked-{variant}.json").read_bytes()
        )
        assert provenance["build_container_digest"] == lock["container_image"]
        assert DIGEST_REFERENCE.fullmatch(lock["container_image"]), lock[
            "container_image"
        ]
        for record in provenance["reproduction"]:
            assert record["inputs_sha256"] == contract.artifact_inputs_sha256(lock)
        images.add(lock["container_image"])
    assert len(images) == 1
    assert "ARG SNAPSHOT=20260913T000000Z" in text
    assert "http://snapshot.ubuntu.com/ubuntu/%s" in text
    for host in ("archive.ubuntu.com", "security.ubuntu.com", "ports.ubuntu.com"):
        assert host not in text
    # The default sources are removed before the only apt-get update.
    assert text.index("rm -f /etc/apt/sources.list") < text.index("apt-get update")
    assert text.count("apt-get update") == 1
    packages = re.findall(r'"([a-z0-9+.-]+)=\$\{([A-Z0-9_]+)\}"', text)
    assert [name for name, _arg in packages] == [
        "gcc",
        "g++",
        "make",
        "nasm",
        "acpica-tools",
        "uuid-dev",
        "python3",
        "python-is-python3",
    ]
    for _name, arg in packages:
        # Each version is a required build argument without a default.
        assert re.search(rf"^ARG {arg}$", text, re.M), arg
    assert "--no-install-recommends" in text


# --- the two in-build checks' producers ---------------------------


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(
        f"guest_boot_{name.replace('-', '_')}", FIRMWARE / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _mini_edk2(root: Path) -> Path:
    files = {
        "Pkg/Plat.dsc": (
            "[Defines]\n  PLATFORM_NAME = Mini\n"
            "[LibraryClasses]\n  FooLib|Pkg/Library/FooLib/FooLib.inf\n"
            "!include Pkg/Include/Extra.dsc.inc\n"
            "[Components]\n  Pkg/Drv/Drv.inf {\n    <LibraryClasses>\n"
            "      NULL|Pkg/Library/BarLib/BarLib.inf\n  }\n"
            "  # Pkg/Ignored/Ignored.inf\n"
            "!include Pkg/Include/Opt.dsc.inc\n"
        ),
        "Pkg/Include/Extra.dsc.inc": (
            "[LibraryClasses]\n!if $(X) == TRUE\n  BazLib|Pkg/Library/BazLib/BazLib.inf\n!endif\n"
        ),
        "Pkg/Drv/Drv.inf": "[Defines]\n  BASE_NAME = Drv\n[Sources]\n  Drv.c\n  Drv.h\n",
        "Pkg/Drv/Drv.c": (
            '#include "Drv.h"\n'
            '  Status = QemuFwCfgFindFile ("etc/planted-a", &Item, &Size);\n'
            "  QemuFwCfgSelectItem (QemuFwCfgItemSmpCpuCount);\n"
            '  /* QemuFwCfgFindFile ("etc/commented-out", &Item, &Size); */\n'
            '  // QemuFwCfgFindFile ("etc/line-comment", &Item, &Size);\n'
            '  Print ("hello world");\n'
        ),
        "Pkg/Drv/Drv.h": '#define PLANTED_B \\\n        "opt/planted/b"\n',
        "Pkg/Library/FooLib/FooLib.inf": "[Sources.X64]\n  X64/Foo.c | GCC\n",
        "Pkg/Library/FooLib/X64/Foo.c": '  QemuFwCfgParseBool (\n    "opt/org.example/Foo", &Value);\n',
        "Pkg/Library/BarLib/BarLib.inf": "[Sources]\n  Bar.c\n",
        "Pkg/Library/BarLib/Bar.c": "  QemuFwCfgSelectItem (QemuFwCfgItemFileDir);\n",
        "Pkg/Library/BazLib/BazLib.inf": "[Sources]\n  Baz.c\n",
        "Pkg/Library/BazLib/Baz.c": '  QemuFwCfgFindFile ("bootorder", &Item, &Size);\n',
        "Pkg/Ignored/Ignored.inf": "[Sources]\n  Ignored.c\n",
        "Pkg/Include/Opt.dsc.inc": (
            "  Pkg/Library/OptLib/OptLib.inf {\n    <PcdsFixedAtBuild>\n"
            '      gPkg.PcdEntryPointOverrideFwCfgVarName|"opt/org.example/PcdNamed"\n  }\n'
            '  # "opt/org.example/commented-pcd"\n'
        ),
        "Pkg/Ignored/Ignored.c": '  QemuFwCfgFindFile ("etc/ignored", &Item, &Size);\n',
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _names_list(path: Path, names: list[str], selectors: list[str]) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema": "chutes.amd-sev-checked-fwcfg-names.v1",
                "version": 1,
                "names": [{"name": name, "handling": "test"} for name in names],
                "selectors": [
                    {"name": name, "handling": "test"} for name in selectors
                ],
            }
        )
    )
    return path


def test_the_fwcfg_name_scan_finds_planted_names_in_both_modes(tmp_path, capsys):
    scanner = _load_tool("scan-fwcfg-names")
    root = _mini_edk2(tmp_path / "edk2")
    out = tmp_path / "dsc.json"
    assert (
        scanner.main(
            ["dsc", "--edk2", str(root), "--dsc", "Pkg/Plat.dsc", "--output", str(out)]
        )
        == 0
    )
    result = json.loads(out.read_text())
    assert result["modules"] == sorted(
        [
            "Pkg/Drv/Drv.inf",
            "Pkg/Library/BarLib/BarLib.inf",
            "Pkg/Library/BazLib/BazLib.inf",
            "Pkg/Library/FooLib/FooLib.inf",
            "Pkg/Library/OptLib/OptLib.inf",
        ]
    )
    assert [entry["name"] for entry in result["names"]] == [
        "bootorder",
        "etc/planted-a",
        "opt/org.example/Foo",
        "opt/org.example/PcdNamed",
        "opt/planted/b",
    ]
    # A PCD-valued name lives only in the DSC: found there, never a commented one.
    pcd = next(e for e in result["names"] if e["name"] == "opt/org.example/PcdNamed")
    assert pcd["sources"] == ["Pkg/Include/Opt.dsc.inc"]
    assert result["dsc_files"] == [
        "Pkg/Include/Extra.dsc.inc",
        "Pkg/Include/Opt.dsc.inc",
        "Pkg/Plat.dsc",
    ]
    assert [entry["name"] for entry in result["selectors"]] == [
        "QemuFwCfgItemFileDir",
        "QemuFwCfgItemSmpCpuCount",
    ]
    # Report mode scans exactly the modules the build report names (absolute or relative).
    report = tmp_path / "build-report.txt"
    report.write_text(
        f"Module INF Path: {root}/Pkg/Drv/Drv.inf\n  Pkg/Library/FooLib/FooLib.inf\n"
    )
    out = tmp_path / "report.json"
    assert (
        scanner.main(
            [
                "report",
                "--edk2",
                str(root),
                "--report",
                str(report),
                "--dsc",
                "Pkg/Plat.dsc",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(out.read_text())
    assert result["modules"] == ["Pkg/Drv/Drv.inf", "Pkg/Library/FooLib/FooLib.inf"]
    # The LIBRARY report lists no PCD value, so the built DSC's PCD-valued names are read.
    assert [entry["name"] for entry in result["names"]] == [
        "etc/planted-a",
        "opt/org.example/Foo",
        "opt/org.example/PcdNamed",
        "opt/planted/b",
    ]
    # A name outside the committed list refuses by name.
    committed = _names_list(
        tmp_path / "names.json",
        ["etc/planted-a", "opt/planted/b"],
        ["QemuFwCfgItemSmpCpuCount"],
    )
    capsys.readouterr()
    assert (
        scanner.main(
            [
                "report",
                "--edk2",
                str(root),
                "--report",
                str(report),
                "--dsc",
                "Pkg/Plat.dsc",
                "--names",
                str(committed),
                "--output",
                str(tmp_path / "r2.json"),
            ]
        )
        == scanner.OUTSIDE_EXIT
    )
    assert "fw_cfg name opt/org.example/Foo" in capsys.readouterr().err
    complete = _names_list(
        tmp_path / "complete.json",
        [
            "etc/planted-a",
            "opt/planted/b",
            "opt/org.example/Foo",
            "opt/org.example/PcdNamed",
        ],
        ["QemuFwCfgItemSmpCpuCount"],
    )
    assert (
        scanner.main(
            [
                "report",
                "--edk2",
                str(root),
                "--report",
                str(report),
                "--dsc",
                "Pkg/Plat.dsc",
                "--names",
                str(complete),
                "--output",
                str(tmp_path / "r3.json"),
            ]
        )
        == 0
    )


def _mini_amd_sev(root: Path) -> Path:
    """A synthetic tree with edk2-stable202605's SD-card and TPM structure: the define in an
    included defines file, the SD/MMC components with their fw_cfg entry-point override PCD
    under ``!if $(SDCARD_ENABLE) == TRUE`` (OvmfOptHwDefines.dsc.inc:10,
    OvmfOptHwComponents.dsc.inc:16-24), the TPM components under ``TPM2_ENABLE``."""

    files = {
        "Plat/Plat.dsc": (
            "[Defines]\n  PLATFORM_NAME = Mini\n"
            "!include Inc/OptHwDefines.dsc.inc\n"
            "[Components]\n  Pkg/Pei/Pei.inf\n"
            "!include Inc/OptHwComponents.dsc.inc\n"
        ),
        "Inc/OptHwDefines.dsc.inc": (
            "  DEFINE SDCARD_ENABLE           = TRUE\n  DEFINE TPM2_ENABLE = FALSE\n"
        ),
        "Inc/OptHwComponents.dsc.inc": (
            "!if $(SDCARD_ENABLE) == TRUE\n"
            "  Pkg/SdMmc/SdMmc.inf {\n    <LibraryClasses>\n"
            "      UefiDriverEntryPoint|Pkg/Override/Override.inf\n"
            "    <PcdsFixedAtBuild>\n"
            '      gPkg.PcdEntryPointOverrideFwCfgVarName|"opt/org.tianocore/SDCardSupport"\n'
            "  }\n"
            "  Pkg/Sd/Sd.inf\n"
            "!include Inc/SdExtra.dsc.inc\n"
            "!else\n"
            "  Pkg/NoSd/NoSd.inf\n"
            "!endif\n"
            "!if $(TPM2_ENABLE) == TRUE\n"
            "  Pkg/Tcg2/Tcg2.inf\n"
            "!endif\n"
        ),
        "Inc/SdExtra.dsc.inc": "  Pkg/SdExtra/SdExtra.inf\n",
        "Pkg/Pei/Pei.inf": "[Sources]\n  Pei.c\n",
        "Pkg/Pei/Pei.c": (
            '  AsciiSPrint (Path, sizeof (Path), "opt/org.tianocode/sp800155evt/%d", I);\n'
        ),
        "Pkg/SdMmc/SdMmc.inf": "[Sources]\n  SdMmc.c\n",
        "Pkg/SdMmc/SdMmc.c": "  Media = Read ();\n",
        "Pkg/Override/Override.inf": "[Sources]\n  Override.c\n",
        "Pkg/Override/Override.c": (
            "  QemuFwCfgParseBool (FixedPcdGetPtr (PcdEntryPointOverrideFwCfgVarName), &E);\n"
        ),
        "Pkg/Sd/Sd.inf": "[Sources]\n  Sd.c\n",
        "Pkg/Sd/Sd.c": "  Sd ();\n",
        "Pkg/SdExtra/SdExtra.inf": "[Sources]\n  SdExtra.c\n",
        "Pkg/SdExtra/SdExtra.c": '  QemuFwCfgFindFile ("opt/sd/extra", &Item, &Size);\n',
        "Pkg/NoSd/NoSd.inf": "[Sources]\n  NoSd.c\n",
        "Pkg/NoSd/NoSd.c": "  NoSd ();\n",
        "Pkg/Tcg2/Tcg2.inf": "[Sources]\n  Tcg2.c\n",
        "Pkg/Tcg2/Tcg2.c": '  QemuFwCfgFindFile ("etc/tpm/config", &Item, &Size);\n',
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _scan_names(scanner, argv: list[str], out: Path) -> dict:
    assert scanner.main([*argv, "--output", str(out)]) == 0
    return json.loads(out.read_text())


def test_the_dsc_scan_under_the_recipe_flags_reports_sdcard_support_unconsumed(
    builder, tmp_path
):
    # Without flags the DSC mode reads every branch. Under the recipe's flags the SDCARD_ENABLE
    # branch is decided (a command-line define overrides the DSC's DEFINE), so its name and consumers
    # are not read; a condition no flag decides (TPM2_ENABLE) stays over-approximated.
    scanner = _load_tool("scan-fwcfg-names")
    root = _mini_amd_sev(tmp_path / "edk2")
    base = ["dsc", "--edk2", str(root), "--dsc", "Plat/Plat.dsc"]
    plain = _scan_names(scanner, base, tmp_path / "plain.json")
    assert plain["defines"] == {}
    assert "opt/org.tianocore/SDCardSupport" in [n["name"] for n in plain["names"]]
    assert {
        "Pkg/SdMmc/SdMmc.inf",
        "Pkg/Override/Override.inf",
        "Pkg/Sd/Sd.inf",
        "Pkg/SdExtra/SdExtra.inf",
        "Pkg/NoSd/NoSd.inf",
        "Pkg/Tcg2/Tcg2.inf",
    } <= set(plain["modules"])
    flagged = _scan_names(
        scanner, [*base, *builder.CHECKED_BUILD_FLAGS], tmp_path / "flags.json"
    )
    assert flagged["defines"] == {"SDCARD_ENABLE": "FALSE"}
    names = [entry["name"] for entry in flagged["names"]]
    assert "opt/org.tianocore/SDCardSupport" not in names
    assert "opt/sd/extra" not in names
    assert names == ["etc/tpm/config", "opt/org.tianocode/sp800155evt/%d"]
    assert flagged["modules"] == [
        "Pkg/NoSd/NoSd.inf",
        "Pkg/Pei/Pei.inf",
        "Pkg/Tcg2/Tcg2.inf",
    ]
    # The excluded branch's !include is not read at all.
    assert "Inc/SdExtra.dsc.inc" in plain["dsc_files"]
    assert "Inc/SdExtra.dsc.inc" not in flagged["dsc_files"]
    # The build report mode reads the DSC's PCD values under the same flags.
    report = tmp_path / "build-report.txt"
    report.write_text("Module INF Path: Pkg/Pei/Pei.inf\n")
    reported = _scan_names(
        scanner,
        [
            "report",
            "--edk2",
            str(root),
            "--report",
            str(report),
            "--dsc",
            "Plat/Plat.dsc",
            *builder.CHECKED_BUILD_FLAGS,
        ],
        tmp_path / "report.json",
    )
    assert [entry["name"] for entry in reported["names"]] == [
        "opt/org.tianocode/sp800155evt/%d"
    ]


def test_only_a_build_define_decides_a_dsc_conditional(tmp_path):
    scanner = _load_tool("scan-fwcfg-names")
    defines = {"A": "TRUE", "B": "FALSE", "S": "STATIC"}
    assert scanner.decide("$(A) == TRUE", defines) is True
    assert scanner.decide("$(A) != TRUE", defines) is False
    assert scanner.decide("$(B) == TRUE", defines) is False
    assert scanner.decide("$(B) != TRUE", defines) is True
    assert scanner.decide("$(b) == true", defines) is None  # not a macro name
    assert scanner.decide("$(B) == false", defines) is True  # edk2 booleans, any case
    for undecided in (
        "$(C) == TRUE",  # no such build define: both branches are read
        "$(S) == STATIC",  # not a boolean comparison
        "$(A) == TRUE || $(B) == TRUE",
        "($(A) == TRUE)",
        "$(A)",
    ):
        assert scanner.decide(undecided, defines) is None, undecided
    dsc = tmp_path / "x.dsc"
    dsc.write_text(
        "  one.inf\n"
        "!if $(A) == TRUE\n  two.inf\n!elseif $(C) == TRUE\n  three.inf\n"
        "!else\n  four.inf\n!endif\n"
        "!if $(B) == TRUE\n  five.inf\n!elseif $(C) == TRUE\n  six.inf\n"
        "!elseif $(A) == TRUE\n  seven.inf\n!else\n  eight.inf\n!endif\n"
        "!ifdef $(A)\n  nine.inf\n!else\n  ten.inf\n!endif\n"
        "!if $(B) == TRUE\n!if $(C) == TRUE\n  eleven.inf\n!else\n  twelve.inf\n!endif\n"
        "!endif\n"
    )
    unresolved: list[str] = []
    lines = [
        line
        for _file, line in scanner.dsc_lines(
            tmp_path, "x.dsc", defines, unresolved, set()
        )
    ]
    # A decided TRUE branch shuts every later branch (also after an undecided elseif); a
    # decided FALSE branch leaves the next one open; ifdef is never decided (both read); a
    # branch inside a decided-out branch is never read.
    assert lines == [
        "one.inf",
        "two.inf",
        "six.inf",
        "seven.inf",
        "nine.inf",
        "ten.inf",
    ]
    assert unresolved == []
    for bad in (["SDCARD_ENABLE"], ["sd=FALSE"], ["A=TRUE", "A=FALSE"], ["A="]):
        with pytest.raises(ValueError):
            scanner.parse_defines(bad)


def _guard_cc() -> str:
    """The C compiler for the guard core."""

    for candidate in (
        os.environ.get("CC"),
        shutil.which("gcc"),
        shutil.which("cc"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    raise AssertionError("a C compiler is a fail-not-skip prerequisite (set CC)")


_WRONG_CORE = r"""
typedef int (*CHUTES_PTG_SHA384) (void *, const unsigned char *, unsigned long,
                                  const unsigned char *, unsigned long, unsigned char *);
typedef struct { unsigned long items; } CHUTES_PTG_STATE;
unsigned long ChutesPtgStateSize (void) { return sizeof (CHUTES_PTG_STATE); }
void ChutesPtgInit (CHUTES_PTG_STATE *s) { s->items = 0; }
int ChutesPtgExtend (CHUTES_PTG_STATE *s, CHUTES_PTG_SHA384 h, void *c,
                     const unsigned char *d, unsigned long n) {
  (void) h; (void) c; (void) d; (void) n; s->items++; return 1; }
unsigned long ChutesPtgItems (const CHUTES_PTG_STATE *s) { return s->items; }
void ChutesPtgRender (const CHUTES_PTG_STATE *s, char *hex) {
  int i; (void) s; for (i = 0; i < 96; i++) hex[i] = '0'; hex[96] = 0; }
int ChutesPtgDecide (const CHUTES_PTG_STATE *s, const char *c, unsigned long n) {
  (void) s; (void) c; (void) n; return 0; }
"""


def _tiny_vectors(path: Path) -> Path:
    import base64
    import zlib

    data = b"a loader script"
    transcript = bytes(48)
    transcript = hashlib.sha384(transcript + hashlib.sha384(data).digest()).hexdigest()
    path.write_text(
        json.dumps(
            {
                "schema": "chutes.snp-platform-transcript-vectors.v1",
                "version": 1,
                "enforcement": "ovmf-fwcfg-transcript-v1",
                "token_key": "chutes.platform_tables=",
                "item_sets": [
                    {
                        "id": "tiny",
                        "items": [
                            {
                                "name": "etc/table-loader",
                                "size": len(data),
                                "sha256": hashlib.sha256(data).hexdigest(),
                                "zlib_base64": base64.b64encode(
                                    zlib.compress(data)
                                ).decode(),
                            }
                        ],
                        "transcript": transcript,
                    }
                ],
                "cases": [
                    {
                        "id": "member",
                        "item_set": "tiny",
                        "cmdline_hex": f"ro chutes.platform_tables={transcript}\0".encode().hex(),
                        "decision": "accept",
                    },
                    {
                        "id": "untokened",
                        "item_set": "tiny",
                        "cmdline_hex": b"ro\0".hex(),
                        "decision": "unchecked",
                    },
                ],
            }
        )
    )
    return path


def test_the_guard_vector_driver_names_every_disagreement(tmp_path, capsys):
    driver = _load_tool("platform_guard_vectors")
    core = tmp_path / "wrong.c"
    core.write_text(_WRONG_CORE)
    vectors = _tiny_vectors(tmp_path / "vectors.json")
    assert (
        driver.main(
            ["--cc", _guard_cc(), "--core", str(core), "--vectors", str(vectors)]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "item set tiny: transcript" in err
    assert "case untokened: accept != unchecked" in err
    assert "case member" not in err
    # A missing compiler fails (exit 2), never skips.
    assert (
        driver.main(
            [
                "--cc",
                str(tmp_path / "no-such-cc"),
                "--core",
                str(core),
                "--vectors",
                str(vectors),
            ]
        )
        == 2
    )
    assert "is not usable" in capsys.readouterr().err
    # An unknown vector file refuses.
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "other"}))
    with pytest.raises(
        ValueError, match="is not a chutes.snp-platform-transcript-vectors.v1"
    ):
        driver.main(["--cc", _guard_cc(), "--core", str(core), "--vectors", str(bad)])
