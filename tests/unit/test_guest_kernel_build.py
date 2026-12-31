"""The reproducible guest-kernel bzImage recipe, its locks and the image build.

``guest-tools/kernel/build-reproducible.py`` runs without a container: every ``docker`` call is a
stub and the kernel artefacts it reads are synthetic. The common role's managed kernel replacement
is rendered with Jinja, and each ``Dockerfile.kernel-*`` is checked by reading its source.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import struct
import subprocess
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "guest-tools/kernel"
BUILD_INPUTS = ROOT / "guest-tools/build-inputs"
GUEST = ROOT / "ansible/guest"
# The CPU line's committed build-input lock is the one of ansible/guest/VERSION.
CPU_LOCK_NAME = f"cpu-{(GUEST / 'VERSION').read_text().strip()}.json"
CPU_LINE = "7.0.0-30-generic"
# The GPU images' and the managed bare-metal CPU images' line; its lock's own tests are in
# chutes-guest-boot.
GPU_LINE = "7.0.0-56-generic"
HWE_LINE = "7.0.0-28-generic"
LOCKS = {
    GPU_LINE: BUILD_INPUTS / "kernel-7.0.0-56.56.json",
    CPU_LINE: BUILD_INPUTS / "kernel-7.0.0-30.30.json",
    HWE_LINE: BUILD_INPUTS / "kernel-hwe-7.0.0-28.28.json",
}
# The fetched source packages' digests (the archive's signed Sources index).
SOURCES = {
    CPU_LINE: {
        "dsc_sha256": "c084e9d092d1405f8c04669148b3355d30733bda58168b2fa2f78948b3e62b7e",
        "files": [
            {
                "name": "linux_7.0.0-30.30.diff.gz",
                "sha256": "35f9f52942d6eca65b4734045482bb45c6616f06cc6faba75c96feebf58556cf",
            },
            {
                "name": "linux_7.0.0.orig.tar.gz",
                "sha256": "c6343795c8c7e4feff55f5b309365c8e0eaf49cd6abcb412e32315313f149536",
            },
        ],
    },
    HWE_LINE: {
        "dsc_sha256": "f987280aa2fc05d91d792933c5512cfb9302662f3a20ddf270e855b138065972",
        "files": [
            {
                "name": "linux-hwe-7.0_7.0.0-28.28~24.04.1.diff.gz",
                "sha256": "b11f88c0a3100c83ea91e5d3af3135ffabe7c629d975cfd22ebf61153a9fe56d",
            },
            {
                "name": "linux-hwe-7.0_7.0.0.orig.tar.gz",
                "sha256": "c6343795c8c7e4feff55f5b309365c8e0eaf49cd6abcb412e32315313f149536",
            },
        ],
    },
}
# The official configs' toolchain records (config-<release>:5-16, :31/:33, :328-330).
OFFICIAL_TOOLS = {
    CPU_LINE: {
        "gcc": {
            "driver": "x86_64-linux-gnu-gcc",
            "CONFIG_CC_VERSION_TEXT": "x86_64-linux-gnu-gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
            "CONFIG_GCC_VERSION": "150200",
        },
        "binutils": {"CONFIG_AS_VERSION": "24600", "CONFIG_LD_VERSION": "24600"},
        "pahole": {"CONFIG_PAHOLE_VERSION": "131"},
        "rustc": {
            "driver": "rustc",
            "CONFIG_RUSTC_VERSION_TEXT": (
                "rustc 1.93.1 (01f6ddf75 2026-02-11) (built from a source tarball)"
            ),
        },
        "bindgen": {
            "driver": "bindgen",
            "CONFIG_BINDGEN_VERSION_TEXT": "bindgen 0.72.1",
        },
    },
    HWE_LINE: {
        "gcc": {
            "driver": "x86_64-linux-gnu-gcc-13",
            "CONFIG_CC_VERSION_TEXT": (
                "x86_64-linux-gnu-gcc-13 (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0"
            ),
            "CONFIG_GCC_VERSION": "130300",
        },
        "binutils": {"CONFIG_AS_VERSION": "24200", "CONFIG_LD_VERSION": "24200"},
        "pahole": {"CONFIG_PAHOLE_VERSION": "125"},
        "rustc": {
            "driver": "rustc-1.91",
            "CONFIG_RUSTC_VERSION_TEXT": (
                "rustc 1.91.1 (ed61e7d7e 2025-11-07) (built from a source tarball)"
            ),
        },
        "bindgen": {
            "driver": "bindgen-0.65",
            "CONFIG_BINDGEN_VERSION_TEXT": "bindgen 0.65.1",
        },
    },
}
PEM_PATH = "/chutes/inputs/module-cert.pem"
# The declared build: the official config and module certificate digests each
# line's input step read, and the bzImage both builders reproduced. Each line's build container is
# read from its declared lock: the reproducible image of the line's Dockerfile, named by digest only.
DIGEST_REFERENCE = re.compile(
    r"chutes-guest-boot/kernel-(?:7\.0\.0-30|hwe-7\.0\.0-28)@sha256:[0-9a-f]{64}"
)
DECLARED = {
    CPU_LINE: {
        "config_sha256": "b07d3cb0d53236b021d73038e315018801fa6b843529d53129ad94a2a5233bf6",
        "signing_cert_sha256": (
            "ea8304311a59121e9d37b4a2df96eb3d01d69a2952e13a8b20ba5de2a40173ca"
        ),
        "expected_sha256": "94d4efd4fca2f9812d6fa18fb6bb8928da0534f6e59f547ce363680377543969",
    },
    HWE_LINE: {
        "config_sha256": "1c4045cfd6aa6d01a81eb3db022d34c043fe32bc4ea099d4beb7b427e9b675b2",
        "signing_cert_sha256": (
            "36517f186aea5b63f696fce3c4b050232b67bc9b4e702c82913de4b8f11e09a7"
        ),
        "expected_sha256": "c6b8ad3122724d8e8f90bed69ea6e29fce5d1c5f73c8845c6d61eadb50465ac6",
    },
}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def builder():
    return _load("kernel_build_reproducible", KERNEL / "build-reproducible.py")


def _forbidden(*args, **kwargs):
    raise AssertionError(f"no process may run before the lock is qualified: {args!r}")


# --- synthetic kernel artefacts ------------------------------------------------------------------

BASE = 0xFFFFFFFF81000000
INIT_BASE = 0xFFFFFFFF83000000
CERTIFICATE = b"\x30\x82\x01\x0a" + bytes(range(256)) + b"\x02\x03\x01\x00\x01"


def synthetic_vmlinux(
    line: str, *, certificate: bytes = CERTIFICATE
) -> tuple[bytes, str]:
    """An ELF64 image with ``.rodata`` (linux_banner) and ``.init.rodata`` (the certificate
    list and ``module_cert_size``), and its ``System.map``."""

    banner = (
        f"Linux version {line} (chutes@chutes-kernel-build) (gcc) #1 SMP Fri Jul 31 "
        "16:27:29 UTC 2026\n"
    ).encode("ascii") + b"\0"
    rodata = b"\0" * 16 + banner + b"\0" * 64
    padded = certificate + b"\0" * (-len(certificate) % 8)
    init = padded + b"OTHERCERTS" + b"\0" * 6 + struct.pack("<Q", len(certificate))
    size_offset = len(padded) + 16
    header_size = 64
    rodata_offset = header_size
    init_offset = rodata_offset + len(rodata)
    shoff = init_offset + len(init)
    sections = [
        b"\0" * 64,
        struct.pack(
            "<IIQQQQIIQQ", 1, 1, 0x2, BASE, rodata_offset, len(rodata), 0, 0, 8, 0
        ),
        struct.pack(
            "<IIQQQQIIQQ", 2, 1, 0x2, INIT_BASE, init_offset, len(init), 0, 0, 8, 0
        ),
    ]
    elf_header = (
        b"\x7fELF\x02\x01\x01"
        + b"\0" * 9
        + struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 3, 0)
    )
    data = elf_header + rodata + init + b"".join(sections)
    system_map = "\n".join(
        [
            f"{BASE:016x} T _text",
            f"{BASE + 16:016x} R linux_banner",
            f"{INIT_BASE:016x} D system_certificate_list",
            f"{INIT_BASE + size_offset:016x} D module_cert_size",
            "",
        ]
    )
    return data, system_map


def synthetic_bzimage(line: str) -> bytes:
    image = bytearray(0x800)
    image[0x202:0x206] = b"HdrS"
    struct.pack_into("<H", image, 0x20E, 0x400 - 0x200)
    version = f"{line} (chutes@chutes-kernel-build) #30-Ubuntu SMP".encode("ascii")
    image[0x400 : 0x400 + len(version)] = version
    return bytes(image) + b"payload"


def synthetic_tree(
    root: Path,
    line: str,
    *,
    release: str | None = None,
    header_line: str | None = None,
    banner_line: str | None = None,
    certificate: bytes = CERTIFICATE,
    x509: bytes = CERTIFICATE,
    pem: bool = False,
) -> Path:
    tree = root / "linux"
    (tree / "include/config").mkdir(parents=True)
    (tree / "arch/x86/boot").mkdir(parents=True)
    (tree / "certs").mkdir(parents=True)
    (tree / "include/config/kernel.release").write_text((release or line) + "\n")
    (tree / "arch/x86/boot/bzImage").write_bytes(synthetic_bzimage(header_line or line))
    vmlinux, system_map = synthetic_vmlinux(
        banner_line or line, certificate=certificate
    )
    (tree / "vmlinux").write_bytes(vmlinux)
    (tree / "System.map").write_text(system_map)
    (tree / "certs/signing_key.x509").write_bytes(x509)
    if pem:
        (tree / "certs/signing_key.pem").write_text("-----BEGIN PRIVATE KEY-----\n")
    return tree


def official_config(line: str, *, deviation_unset: bool = True) -> str:
    tools = OFFICIAL_TOOLS[line]
    lines = [
        "#",
        "# Automatically generated file; DO NOT EDIT.",
        "# Linux/x86 7.0.12 Kernel Configuration",
        "#",
        f'CONFIG_CC_VERSION_TEXT="{tools["gcc"]["CONFIG_CC_VERSION_TEXT"]}"',
        "CONFIG_CC_IS_GCC=y",
        f"CONFIG_GCC_VERSION={tools['gcc']['CONFIG_GCC_VERSION']}",
        f"CONFIG_AS_VERSION={tools['binutils']['CONFIG_AS_VERSION']}",
        f"CONFIG_LD_VERSION={tools['binutils']['CONFIG_LD_VERSION']}",
        f"CONFIG_PAHOLE_VERSION={tools['pahole']['CONFIG_PAHOLE_VERSION']}",
        'CONFIG_LOCALVERSION=""',
        "# CONFIG_LOCALVERSION_AUTO is not set",
        "CONFIG_RUST=y",
        f'CONFIG_RUSTC_VERSION_TEXT="{tools["rustc"]["CONFIG_RUSTC_VERSION_TEXT"]}"',
        f'CONFIG_BINDGEN_VERSION_TEXT="{tools["bindgen"]["CONFIG_BINDGEN_VERSION_TEXT"]}"',
        'CONFIG_MODULE_SIG_KEY="certs/signing_key.pem"',
        "CONFIG_DEBUG_INFO_BTF_MODULES=y",
    ]
    if deviation_unset:
        lines.append("# CONFIG_MODULE_ALLOW_BTF_MISMATCH is not set")
    return "\n".join(lines) + "\n"


def committed_lock(line: str) -> dict:
    return json.loads(LOCKS[line].read_bytes())


def undeclared_lock(line: str) -> dict:
    """The committed lock in its undeclared form: its build-step inputs (the patch set
    aside) ``not-declared``, no records and no declared digest."""

    lock = committed_lock(line)
    lock.pop("expected_sha256")
    lock.update(
        status="not-declared",
        records=[],
        config_sha256="not-declared",
        signing_cert_sha256="not-declared",
        container_image="not-declared",
        tool_versions="not-declared",
    )
    return lock


def ready_lock(builder, tmp_path: Path, line: str = CPU_LINE) -> dict:
    """A record-ready lock (build-step inputs filled; one synthetic patch the recipe knows; not
    declared: no records, no expected digest)."""

    patch_dir = tmp_path / "kernel" / builder.LINES[line]["patch_dir"]
    patch_dir.mkdir(parents=True)
    (patch_dir / "0001-test.patch").write_text(
        "test patch\n--- a/init/test.c\n+++ b/init/test.c\n@@ -1 +1 @@\n-a\n+b\n"
    )
    builder.KERNEL_DIR = tmp_path / "kernel"
    builder.KERNEL_PATCHES[line] = {"0001-test.patch": ("init/test.c",)}
    lock = undeclared_lock(line)
    lock.update(
        config_sha256=hashlib.sha256(official_config(line).encode()).hexdigest(),
        signing_cert_sha256=hashlib.sha256(CERTIFICATE).hexdigest(),
        patches=[
            {
                "path": builder.LINES[line]["patch_dir"] + "/0001-test.patch",
                "sha256": hashlib.sha256(
                    (patch_dir / "0001-test.patch").read_bytes()
                ).hexdigest(),
            }
        ],
        container_image="registry.example/kernel@sha256:" + "3" * 64,
        tool_versions=json.loads(json.dumps(OFFICIAL_TOOLS[line])),
    )
    return lock


# --- the committed locks --------------------------------------------------------------------------


@pytest.mark.parametrize("line", [CPU_LINE, HWE_LINE])
def test_the_committed_locks_are_declared_and_name_the_line(builder, line):
    payload = LOCKS[line].read_bytes()
    lock = json.loads(payload)
    assert (
        payload
        == (json.dumps(lock, sort_keys=True, separators=(",", ":")) + "\n").encode()
    )
    assert lock["schema"] == "chutes.kernel-build-lock.v1" and lock["version"] == 1
    # Declared from two equal build records.
    assert (lock["status"], lock["line"]) == ("declared", line)
    assert lock["expected_sha256"] == DECLARED[line]["expected_sha256"]
    assert lock["source"] == SOURCES[line]
    assert lock["config_deviations"] == ["CONFIG_MODULE_ALLOW_BTF_MISMATCH=y"]
    # The build step's inputs, filled by the build step: the line's container, the official
    # config and certificate digests and the official toolchain records, and the patch set.
    for key in ("config_sha256", "signing_cert_sha256"):
        assert lock[key] == DECLARED[line][key], key
    # The line's own build container, by digest (bound below by both
    # records' inputs digest), not the other line's.
    assert DIGEST_REFERENCE.fullmatch(lock["container_image"]), lock["container_image"]
    other = HWE_LINE if line == CPU_LINE else CPU_LINE
    assert (
        lock["container_image"]
        != json.loads(LOCKS[other].read_bytes())["container_image"]
    )
    assert lock["tool_versions"] == OFFICIAL_TOOLS[line]
    assert set(builder.BUILD_STEP_KEYS) == {
        "config_sha256",
        "signing_cert_sha256",
        "patches",
        "container_image",
        "tool_versions",
    }
    sys.path.insert(0, str(ROOT / "guest-tools/scripts"))
    import reproduction_contract as contract

    records = lock["records"]
    assert len(records) == 2
    assert len({item["builder_public_key_sha256"] for item in records}) == 2
    for record in records:
        assert contract.validate_artifact_build_record(record, artifact="kernel")
        assert record["line"] == line
        assert record["inputs_sha256"] == contract.artifact_inputs_sha256(lock)
        assert record["output_sha256"] == lock["expected_sha256"]
    # The declared lock validates for --mode reproduce (records verified on the in-tree model)
    # and refuses record and declare by name.
    assert builder.validate_lock(lock, "reproduce") is lock
    for mode in ("record", "declare"):
        with pytest.raises(ValueError, match="without a declared digest"):
            builder.validate_lock(lock, mode)
    patch_dir = builder.LINES[line]["patch_dir"]
    assert lock["patches"] == [
        {
            "path": f"{patch_dir}/{name}",
            "sha256": hashlib.sha256(
                (KERNEL / patch_dir / name).read_bytes()
            ).hexdigest(),
        }
        for name in sorted(builder.KERNEL_PATCHES[line])
    ]
    assert len(lock["patches"]) == 9
    assert lock["kbuild"] == {
        "user": "chutes",
        "host": "chutes-kernel-build",
        "timestamp": {
            CPU_LINE: "Fri Jul 31 16:27:29 UTC 2026",
            HWE_LINE: "Wed Jul 01 09:48:13 UTC 2026",
        }[line],
        "version": {CPU_LINE: "30-Ubuntu", HWE_LINE: "28~24.04.1-Ubuntu"}[line],
        "make_overrides": [
            f"CONFIG_MODULE_SIG_KEY={PEM_PATH}",
            "JOBS=1",
            f"KERNELRELEASE={line}",
        ],
    }
    # The changelog dates (debian.master/changelog:8; debian.hwe-7.0/changelog:3091).
    assert (
        lock["source_date_epoch"] == {CPU_LINE: 1785515249, HWE_LINE: 1782899293}[line]
    )


@pytest.mark.parametrize("mode", ["inputs", "record", "declare", "reproduce"])
@pytest.mark.parametrize("line", [CPU_LINE, HWE_LINE])
def test_a_committed_lock_refuses_before_any_container(
    builder, tmp_path, monkeypatch, line, mode
):
    # The undeclared lock refuses by name before any process.
    undeclared = tmp_path / "undeclared.json"
    undeclared.write_text(json.dumps(undeclared_lock(line)))
    with (
        patch.object(builder.subprocess, "run", _forbidden),
        patch.object(builder.subprocess, "check_output", _forbidden),
        pytest.raises(ValueError, match="not qualified; no build started"),
    ):
        builder.main(
            [
                "--mode",
                mode,
                "--lock",
                str(undeclared),
                "--output",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()
    # The committed, declared lock: record and declare refuse it by name; inputs and reproduce
    # validate it and refuse their missing arguments, all before any process.
    message = {
        "inputs": "--mode inputs needs --source",
        "record": "without a declared digest",
        "declare": "without a declared digest",
        "reproduce": "--mode reproduce needs --source",
    }[mode]
    monkeypatch.delenv("CHUTES_RELEASE_BUILDER_KEYS", raising=False)
    with (
        patch.object(builder.subprocess, "run", _forbidden),
        patch.object(builder.subprocess, "check_output", _forbidden),
        pytest.raises(ValueError, match=message),
    ):
        builder.main(
            [
                "--mode",
                mode,
                "--lock",
                str(LOCKS[line]),
                "--output",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()


def test_a_record_ready_lock_validates_and_record_takes_no_expected_digest(
    builder, tmp_path
):
    lock = ready_lock(builder, tmp_path)
    assert builder.validate_lock(lock, "record") is lock
    with pytest.raises(ValueError, match="no declared digest"):
        builder.validate_lock(lock, "reproduce")
    declared = dict(lock, status="declared", expected_sha256="4" * 64, records=[])
    with pytest.raises(ValueError, match="without a declared digest"):
        builder.validate_lock(declared, "record")
    with pytest.raises(ValueError, match="exactly two build records"):
        builder.validate_lock(declared, "reproduce")


def _mutated(lock: dict, path: tuple, value) -> dict:
    document = json.loads(json.dumps(lock))
    target = document
    for key in path[:-1]:
        target = target[key]
    if value is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return document


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("schema",), "chutes.firmware-build-lock.v1", "not qualified"),
        (("status",), "pending", "not qualified"),
        (("records",), KeyError, "not qualified"),
        (("extra",), 1, "not qualified"),
        (("line",), "7.0.12", "line must be one of"),
        (("line",), HWE_LINE, "make_overrides|source.files|kbuild.version"),
        (("source", "dsc_sha256"), "not-declared", "dsc_sha256 must be a sha256"),
        (("source", "files"), [], "source.files must name exactly"),
        (("config_deviations",), [], "config_deviations must be exactly"),
        (
            ("config_deviations",),
            ["CONFIG_MODULE_ALLOW_BTF_MISMATCH=y", "CONFIG_DEBUG_SECTION_MISMATCH=y"],
            "config_deviations must be exactly",
        ),
        (("source_date_epoch",), -1, "non-negative integer"),
        (("source_date_epoch",), "1785515249", "non-negative integer"),
        (("kbuild", "user"), " ", "kbuild.user must be a fixed value"),
        (("kbuild", "version"), "30", "kbuild.version must be 30-Ubuntu"),
        (("kbuild", "extra"), 1, "kbuild must be exactly"),
        (
            ("kbuild", "make_overrides"),
            [
                "CONFIG_MODULE_SIG_KEY=certs/signing_key.pem",
                "JOBS=1",
                f"KERNELRELEASE={CPU_LINE}",
            ],
            "fixed certificate path",
        ),
        (
            ("kbuild", "make_overrides"),
            ["CONFIG_MODULE_SIG_KEY=", "JOBS=1", f"KERNELRELEASE={CPU_LINE}"],
            "fixed certificate path",
        ),
        (
            ("kbuild", "make_overrides"),
            [f"CONFIG_MODULE_SIG_KEY={PEM_PATH}", "JOBS=1", "KERNELRELEASE=7.0.12"],
            "KERNELRELEASE must be the line's official release",
        ),
        (
            ("kbuild", "make_overrides"),
            [
                f"CONFIG_MODULE_SIG_KEY={PEM_PATH}",
                "JOBS=1",
                f"KERNELRELEASE={HWE_LINE}",
            ],
            "KERNELRELEASE must be the line's official release",
        ),
        (
            ("kbuild", "make_overrides"),
            [
                f"CONFIG_MODULE_SIG_KEY={PEM_PATH}",
                "JOBS=4",
                f"KERNELRELEASE={CPU_LINE}",
            ],
            "JOBS must be 1",
        ),
        (
            ("kbuild", "make_overrides"),
            [
                f"CONFIG_MODULE_SIG_KEY={PEM_PATH}",
                "JOBS=1",
                f"KERNELRELEASE={CPU_LINE}",
                "CONFIG_DEBUG_SECTION_MISMATCH=y",
            ],
            "not one of the three command-line overrides",
        ),
        (
            ("kbuild", "make_overrides"),
            [
                f"CONFIG_MODULE_SIG_KEY={PEM_PATH}",
                "JOBS=1",
                f"KERNELRELEASE={CPU_LINE}",
                "LOCALVERSION=",
            ],
            "not one of the three command-line overrides",
        ),
        (
            ("kbuild", "make_overrides"),
            [
                "HOSTCC=gcc",
                f"CONFIG_MODULE_SIG_KEY={PEM_PATH}",
                "JOBS=1",
                f"KERNELRELEASE={CPU_LINE}",
            ],
            "not one of the three command-line overrides",
        ),
        (
            ("kbuild", "make_overrides"),
            [
                "JOBS=1",
                f"CONFIG_MODULE_SIG_KEY={PEM_PATH}",
                f"KERNELRELEASE={CPU_LINE}",
            ],
            "must be exactly",
        ),
        (("config_sha256",), "A" * 64, "config_sha256 must be a sha256"),
        (("signing_cert_sha256",), "x", "signing_cert_sha256 must be a sha256"),
        (("container_image",), "registry.example/kernel:latest", "exact image digest"),
        (("tool_versions", "pahole"), KeyError, "tool_versions lacks pahole"),
        (("tool_versions", "rustc"), KeyError, "tool_versions lacks rustc"),
        (("tool_versions", "bindgen"), KeyError, "tool_versions lacks bindgen"),
        (("tool_versions", "binutils"), KeyError, "tool_versions lacks binutils"),
        (("tool_versions", "gcc"), KeyError, "tool_versions lacks gcc"),
        (("tool_versions", "clang"), {"x": "y"}, "unknown tools"),
        (
            ("tool_versions", "gcc", "driver"),
            "gcc",
            "driver must be x86_64-linux-gnu-gcc",
        ),
        (("tool_versions", "rustc", "driver"), "rustc-1.93", "driver must be rustc"),
        (
            ("tool_versions", "gcc", "CONFIG_CC_VERSION_TEXT"),
            "gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
            "names the compiler driver",
        ),
        (("tool_versions", "pahole", "CONFIG_PAHOLE_VERSION"), "", "exact value"),
        (("patches",), [], "non-empty list"),
        (
            ("patches",),
            [{"path": "patches/other/0001.patch", "sha256": "1" * 64}],
            "is not under",
        ),
    ],
)
def test_the_lock_grammar_refuses_by_name(builder, tmp_path, path, value, message):
    lock = _mutated(ready_lock(builder, tmp_path), path, value)
    with (
        patch.object(builder.subprocess, "run", _forbidden),
        pytest.raises(ValueError, match=message),
    ):
        builder.validate_lock(lock, "record")


def test_an_undeclared_build_step_input_refuses_by_name(builder, tmp_path):
    lock = ready_lock(builder, tmp_path)
    for key in builder.BUILD_STEP_KEYS:
        with pytest.raises(ValueError, match=f"{key} not-declared"):
            builder.validate_lock(dict(lock, **{key: "not-declared"}), "record")
    # The input step needs only the container: it produces the config and certificate digests
    # (a fresh module: ready_lock pointed this one at a synthetic patch set).
    fresh = _load(
        "kernel_build_reproducible_fresh", KERNEL / "build-reproducible.py"
    )
    inputs_ready = dict(
        undeclared_lock(CPU_LINE),
        container_image="registry.example/k@sha256:" + "3" * 64,
    )
    assert fresh.validate_lock(inputs_ready, "inputs") is inputs_ready
    with pytest.raises(ValueError, match="config_sha256, signing_cert_sha256"):
        fresh.validate_lock(inputs_ready, "record")


# --- the official config, the toolchain and the make invocation --------------------------------


def test_tool_versions_must_equal_the_official_config(builder, tmp_path):
    lock = ready_lock(builder, tmp_path)
    builder.check_tool_versions_against_config(lock, official_config(CPU_LINE))
    for tool, symbol, value in (
        ("pahole", "CONFIG_PAHOLE_VERSION", "130"),
        (
            "rustc",
            "CONFIG_RUSTC_VERSION_TEXT",
            "rustc 1.93.0 (x) (built from a source tarball)",
        ),
        ("binutils", "CONFIG_LD_VERSION", "24500"),
        ("bindgen", "CONFIG_BINDGEN_VERSION_TEXT", "bindgen 0.72.0"),
    ):
        broken = _mutated(lock, ("tool_versions", tool, symbol), value)
        with pytest.raises(ValueError, match=f"tool_versions.{tool}.{symbol} differs"):
            builder.check_tool_versions_against_config(
                broken, official_config(CPU_LINE)
            )
    without = official_config(CPU_LINE).replace("CONFIG_PAHOLE_VERSION=131\n", "")
    with pytest.raises(ValueError, match="records no CONFIG_PAHOLE_VERSION"):
        builder.check_tool_versions_against_config(lock, without)


def _fake_toolchain(tmp_path: Path, line: str, **overrides) -> tuple[Path, Path]:
    """Fake drivers on a PATH and a source tree whose version scripts print the line's values
    (or ``overrides``: symbol -> printed value)."""

    tools = OFFICIAL_TOOLS[line]
    values = {
        "CONFIG_CC_VERSION_TEXT": tools["gcc"]["CONFIG_CC_VERSION_TEXT"],
        "CONFIG_GCC_VERSION": tools["gcc"]["CONFIG_GCC_VERSION"],
        "CONFIG_AS_VERSION": tools["binutils"]["CONFIG_AS_VERSION"],
        "CONFIG_LD_VERSION": tools["binutils"]["CONFIG_LD_VERSION"],
        "CONFIG_PAHOLE_VERSION": tools["pahole"]["CONFIG_PAHOLE_VERSION"],
        "CONFIG_RUSTC_VERSION_TEXT": tools["rustc"]["CONFIG_RUSTC_VERSION_TEXT"],
        "CONFIG_BINDGEN_VERSION_TEXT": tools["bindgen"]["CONFIG_BINDGEN_VERSION_TEXT"],
        **overrides,
    }
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    def executable(path: Path, body: str) -> None:
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)

    executable(
        bin_dir / tools["gcc"]["driver"],
        f"printf '%s\\n' '{values['CONFIG_CC_VERSION_TEXT']}' 'Copyright'\n",
    )
    executable(
        bin_dir / tools["rustc"]["driver"],
        f"printf '%s\\n' '{values['CONFIG_RUSTC_VERSION_TEXT']}'\n",
    )
    executable(
        bin_dir / tools["bindgen"]["driver"],
        f"printf '%s\\n' '{values['CONFIG_BINDGEN_VERSION_TEXT']}'\n",
    )
    srctree = tmp_path / "linux"
    (srctree / "scripts").mkdir(parents=True)
    for script, text in (
        ("cc-version.sh", f"GCC {values['CONFIG_GCC_VERSION']}"),
        ("as-version.sh", f"GNU {values['CONFIG_AS_VERSION']}"),
        ("ld-version.sh", f"BFD {values['CONFIG_LD_VERSION']}"),
        ("pahole-version.sh", values["CONFIG_PAHOLE_VERSION"]),
    ):
        (srctree / "scripts" / script).write_text(f"echo '{text}'\n")
    return bin_dir, srctree


@pytest.mark.parametrize("line", [CPU_LINE, HWE_LINE])
def test_the_probe_reproduces_the_official_records(
    builder, tmp_path, monkeypatch, line
):
    lock = ready_lock(builder, tmp_path, line)
    bin_dir, srctree = _fake_toolchain(tmp_path, line)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    probed = builder.probe_tool_versions(lock, srctree)
    builder.check_probed_versions(lock, probed)
    assert (
        probed["CONFIG_CC_VERSION_TEXT"]
        == OFFICIAL_TOOLS[line]["gcc"]["CONFIG_CC_VERSION_TEXT"]
    )


@pytest.mark.parametrize(
    ("symbol", "value", "tool"),
    [
        ("CONFIG_PAHOLE_VERSION", "130", "pahole"),
        (
            "CONFIG_RUSTC_VERSION_TEXT",
            "rustc 1.93.0 (aaaaaaaaa 2026-01-01) (built from a source tarball)",
            "rustc",
        ),
        ("CONFIG_LD_VERSION", "24500", "binutils"),
        ("CONFIG_GCC_VERSION", "150100", "gcc"),
        # The same gcc version under another driver name or another Ubuntu revision.
        ("CONFIG_CC_VERSION_TEXT", "gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0", "gcc"),
        (
            "CONFIG_CC_VERSION_TEXT",
            "x86_64-linux-gnu-gcc (Ubuntu 15.2.0-17ubuntu1) 15.2.0",
            "gcc",
        ),
        ("CONFIG_BINDGEN_VERSION_TEXT", "bindgen 0.71.1", "bindgen"),
    ],
)
def test_a_mismatched_tool_refuses_by_name_before_olddefconfig(
    builder, tmp_path, monkeypatch, symbol, value, tool
):
    lock = ready_lock(builder, tmp_path)
    bin_dir, srctree = _fake_toolchain(tmp_path, CPU_LINE, **{symbol: value})
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    probed = builder.probe_tool_versions(lock, srctree)
    with pytest.raises(ValueError, match=f"the container's {tool} reports {symbol}"):
        builder.check_probed_versions(lock, probed)
    # In the build script the probe exits 44 before olddefconfig and before any make target.
    script = builder.build_script(lock, "linux_7.0.0-30.30.dsc")
    probe = script.index("--inner probe")
    assert probe < script.index("olddefconfig") < script.index("bzImage")
    assert script[probe : script.index("\n", probe)].endswith("|| exit 44")


def test_the_config_stays_byte_identical_apart_from_the_one_deviation(builder):
    official = official_config(CPU_LINE)
    expected = builder.expected_config(official)
    assert expected == official.replace(
        "# CONFIG_MODULE_ALLOW_BTF_MISMATCH is not set",
        "CONFIG_MODULE_ALLOW_BTF_MISMATCH=y",
    )
    builder.check_config(expected, expected)
    for produced in (
        official,  # the deviation dropped
        expected.replace("CONFIG_RUST=y", "# CONFIG_RUST is not set"),
        expected + "CONFIG_DEBUG_SECTION_MISMATCH=y\n",
        expected.replace("CONFIG_PAHOLE_VERSION=131", "CONFIG_PAHOLE_VERSION=130"),
    ):
        with pytest.raises(
            ValueError, match="olddefconfig changed the official config"
        ):
            builder.check_config(expected, produced)
    with pytest.raises(ValueError, match="unset exactly once"):
        builder.expected_config(official_config(CPU_LINE, deviation_unset=False))


@pytest.mark.parametrize("line", [CPU_LINE, HWE_LINE])
def test_the_make_invocation_is_exactly_the_closed_set(builder, tmp_path, line):
    lock = ready_lock(builder, tmp_path, line)
    drivers = OFFICIAL_TOOLS[line]
    variables = builder.make_variables(lock)
    assert variables == [
        f"CC={drivers['gcc']['driver']}",
        f"RUSTC={drivers['rustc']['driver']}",
        f"BINDGEN={drivers['bindgen']['driver']}",
        f"CONFIG_MODULE_SIG_KEY={PEM_PATH}",
        "JOBS=1",
        f"KERNELRELEASE={line}",
    ]
    script = builder.build_script(lock, builder.LINES[line]["dsc"])
    (make_line,) = [item for item in script.splitlines() if item.endswith(" bzImage")]
    assert make_line == 'make -j"$(nproc)" ' + " ".join(variables) + " bzImage"
    (old_line,) = [
        item for item in script.splitlines() if item.endswith(" olddefconfig")
    ]
    assert old_line == "make " + " ".join(variables[:3]) + " olddefconfig"
    assert "CONFIG_DEBUG_SECTION_MISMATCH" not in script and "HOSTCC" not in script
    for extra in (
        "CONFIG_DEBUG_SECTION_MISMATCH=y",
        "LOCALVERSION=",
        "HOSTCC=gcc",
        "HOSTRUSTC=rustc",
        "CROSS_COMPILE=x86_64-linux-gnu-",
    ):
        with pytest.raises(ValueError, match="outside the recipe's closed set"):
            builder.check_make_variables([*variables, extra], lock)
    with pytest.raises(ValueError, match="exactly"):
        builder.check_make_variables(variables[1:], lock)
    with pytest.raises(ValueError, match="CC must be the driver"):
        builder.check_make_variables(["CC=gcc", *variables[1:]], lock)


def test_the_build_environment_and_the_container_are_fixed_and_offline(
    builder, tmp_path
):
    lock = ready_lock(builder, tmp_path)
    environment = builder.kbuild_environment(lock)
    assert environment == {
        "KBUILD_BUILD_TIMESTAMP": "Fri Jul 31 16:27:29 UTC 2026",
        "KBUILD_BUILD_USER": "chutes",
        "KBUILD_BUILD_HOST": "chutes-kernel-build",
        "KBUILD_BUILD_VERSION": "30-Ubuntu",
        "SOURCE_DATE_EPOCH": "1785515249",
        "TZ": "UTC",
        "LC_ALL": "C",
    }
    argv = builder.container_command(
        lock,
        "true",
        mounts=[("/input", tmp_path, True), ("/build", tmp_path / "b", False)],
        environment=environment,
    )
    assert argv[:5] == ["docker", "run", "--rm", "--pull=never", "--network=none"]
    assert argv[5:7] == ["--user", f"{os.getuid()}:{os.getgid()}"]
    assert f"type=bind,src={tmp_path},dst=/input,readonly" in argv
    assert f"type=bind,src={tmp_path / 'b'},dst=/build" in argv
    for name, value in environment.items():
        assert f"{name}={value}" in argv
    assert argv[-4:] == [lock["container_image"], "bash", "-c", "true"]


# --- the post-build check ---------------------------------------------------


def test_the_post_build_check_passes_the_line_and_returns_the_image(builder, tmp_path):
    lock = ready_lock(builder, tmp_path)
    tree = synthetic_tree(tmp_path / "ok", CPU_LINE)
    assert builder.post_build_check(tree, lock) == synthetic_bzimage(CPU_LINE)
    # The reader returns the module certificate span itself.
    vmlinux, system_map = synthetic_vmlinux(CPU_LINE)
    assert builder.module_certificate(vmlinux, system_map) == CERTIFICATE
    assert builder.setup_header_version(synthetic_bzimage(CPU_LINE)).startswith(
        CPU_LINE + " "
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"release": "7.0.12"}, "include/config/kernel.release is '7.0.12'"),
        ({"release": HWE_LINE}, "not the line's release"),
        ({"header_line": "7.0.12"}, "setup-header kernel_version does not name"),
        ({"banner_line": "7.0.12"}, "linux_banner does not name"),
        ({"pem": True}, "holds certs/signing_key.pem"),
        ({"x509": b"\x30other"}, "certs/signing_key.x509 is not the official"),
        (
            {"certificate": b"\x30\x82" + b"\xaa" * 40},
            "module-certificate span is not the official",
        ),
    ],
)
def test_the_post_build_check_refuses_by_name(builder, tmp_path, kwargs, message):
    lock = ready_lock(builder, tmp_path)
    tree = synthetic_tree(tmp_path / "bad", CPU_LINE, **kwargs)
    with pytest.raises(ValueError, match=message):
        builder.post_build_check(tree, lock)


def test_the_reader_refuses_missing_symbols_and_a_bad_image(builder):
    vmlinux, system_map = synthetic_vmlinux(CPU_LINE)
    for symbol in ("system_certificate_list", "module_cert_size"):
        broken = "\n".join(
            line for line in system_map.splitlines() if not line.endswith(symbol)
        )
        with pytest.raises(ValueError, match=f"System.map names {symbol} 0 times"):
            builder.module_certificate(vmlinux, broken)
    with pytest.raises(ValueError, match="not a little-endian ELF64"):
        builder.module_certificate(b"MZ" + vmlinux[2:], system_map)
    with pytest.raises(ValueError, match="no x86 boot setup header"):
        builder.setup_header_version(b"\0" * 0x400)


# --- the record, declare and reproduce flows (the container stubbed) ----------------------------


class _Docker:
    """Stands in for the build container: writes the synthetic build tree into /build."""

    def __init__(
        self, line: str = CPU_LINE, *, exit_code: int = 0, refusal: str = "", **tree
    ):
        self.line = line
        self.exit_code = exit_code
        self.refusal = refusal
        self.tree = tree
        self.runs: list[list[str]] = []
        self._real_run = subprocess.run

    def run(self, argv, **kwargs):
        if argv[0] != "docker":
            # cosign (the record's signature) runs for real.
            return self._real_run(argv, **kwargs)
        self.runs.append(list(argv))
        build = next(
            Path(token.split(",")[1].removeprefix("src="))
            for token in argv
            if token.endswith(",dst=/build")
        )
        if self.exit_code:
            (build / "refusal.txt").write_text(self.refusal + "\n")
            raise subprocess.CalledProcessError(self.exit_code, argv)
        synthetic_tree(build, self.line, **self.tree)
        return subprocess.CompletedProcess(argv, 0)


def _sources(builder, tmp_path: Path, lock: dict) -> tuple[Path, Path, dict]:
    """A synthetic source package and input step directory, with the lock bound to them."""

    line = lock["line"]
    facts = builder.LINES[line]
    source = tmp_path / "source"
    source.mkdir()
    files = []
    for name in facts["source_files"]:
        (source / name).write_bytes(f"synthetic {name}\n".encode())
        files.append(
            {
                "name": name,
                "sha256": hashlib.sha256((source / name).read_bytes()).hexdigest(),
            }
        )
    dsc = "Format: 1.0\nChecksums-Sha256:\n" + "".join(
        f" {entry['sha256']} 1 {entry['name']}\n" for entry in files
    )
    (source / facts["dsc"]).write_text(dsc)
    lock = dict(
        lock,
        source={
            "dsc_sha256": hashlib.sha256(dsc.encode()).hexdigest(),
            "files": sorted(files, key=lambda entry: entry["name"]),
        },
    )
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "config").write_text(official_config(line))
    (inputs / "module-cert.der").write_bytes(CERTIFICATE)
    (inputs / "module-cert.pem").write_text(builder.certificate_pem(CERTIFICATE))
    return source, inputs, lock


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    from builder_keys_testkit import CosignKey

    directory = tmp_path_factory.mktemp("kernel-builder-keys")
    return {name: CosignKey(directory, name) for name in ("alpha", "beta")}


def _record(builder, tmp_path, lock_path, source, inputs, key, out, docker):
    with patch.object(builder.subprocess, "run", docker.run):
        builder.main(
            [
                "--mode",
                "record",
                "--lock",
                str(lock_path),
                "--source",
                str(source),
                "--inputs",
                str(inputs),
                "--output",
                str(tmp_path / out),
                "--signing-key",
                str(key.private),
                "--builder-public-key",
                str(key.public),
            ]
        )
    return tmp_path / out


def test_record_declare_and_reproduce(builder, tmp_path, monkeypatch, keys):
    from builder_keys_testkit import cosign_environment, write_registry

    monkeypatch.setenv("PATH", cosign_environment()["PATH"])
    monkeypatch.setenv("COSIGN_PASSWORD", "")
    contract = builder._contract()
    monkeypatch.delenv(contract.BUILDER_KEYS_ENV, raising=False)
    source, inputs, lock = _sources(builder, tmp_path, ready_lock(builder, tmp_path))
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock))
    docker = _Docker()
    a = _record(
        builder, tmp_path, lock_path, source, inputs, keys["alpha"], "record-a", docker
    )
    assert sorted(item.name for item in a.iterdir()) == [
        "kernel-build-record.json",
        f"vmlinuz-{CPU_LINE}",
    ]
    record = contract.load_document(a / "kernel-build-record.json")
    contract.validate_artifact_build_record(record, artifact="kernel")
    assert record["line"] == CPU_LINE
    assert record["inputs_sha256"] == contract.artifact_inputs_sha256(lock)
    assert (
        record["output_sha256"]
        == hashlib.sha256(synthetic_bzimage(CPU_LINE)).hexdigest()
    )
    (argv,) = docker.runs
    assert argv[:5] == ["docker", "run", "--rm", "--pull=never", "--network=none"]
    for target in (
        "/input",
        "/chutes/inputs",
        "/chutes/recipe",
        "/chutes/patches",
        "/chutes/lock.json",
    ):
        assert any(token.endswith(f",dst={target},readonly") for token in argv), target
    script = argv[-1]
    assert script.index("dpkg-source --no-check -x") < script.index("python3 - <<'PY'")
    assert (
        "kernel patch applier: " in script
        and "amd-sev-checked patch applier" not in script
    )
    # Nothing but the output directory remains.
    assert sorted(item.name for item in tmp_path.iterdir()) == sorted(
        ["kernel", "source", "inputs", "lock.json", "record-a"]
    )
    b = _record(
        builder,
        tmp_path,
        lock_path,
        source,
        inputs,
        keys["beta"],
        "record-b",
        _Docker(),
    )
    registry = write_registry(
        tmp_path / "builders.json", [("alpha", keys["alpha"]), ("beta", keys["beta"])]
    )
    declared_path = tmp_path / "declared.json"
    real_run = subprocess.run

    def no_container(argv, **kwargs):
        # Declaring reads only the two records (cosign verifies them); no container runs.
        return _forbidden(argv) if argv[0] == "docker" else real_run(argv, **kwargs)

    with patch.object(builder.subprocess, "run", no_container):
        builder.main(
            [
                "--mode",
                "declare",
                "--lock",
                str(lock_path),
                "--record",
                str(a / "kernel-build-record.json"),
                "--record",
                str(b / "kernel-build-record.json"),
                "--builder-keys",
                str(registry),
                "--output",
                str(declared_path),
            ]
        )
    declared = json.loads(declared_path.read_bytes())
    assert declared["status"] == "declared"
    assert declared["expected_sha256"] == record["output_sha256"]
    with patch.object(builder.subprocess, "run", _Docker().run):
        builder.main(
            [
                "--mode",
                "reproduce",
                "--lock",
                str(declared_path),
                "--source",
                str(source),
                "--inputs",
                str(inputs),
                "--output",
                str(tmp_path / "reproduced"),
                "--builder-keys",
                str(registry),
            ]
        )
    assert [item.name for item in (tmp_path / "reproduced").iterdir()] == [
        f"vmlinuz-{CPU_LINE}"
    ]
    # Other bytes than the declared digest refuse and publish nothing.
    with (
        patch.object(builder.subprocess, "run", _Docker().run),
        patch.object(builder, "post_build_check", lambda tree, lock: b"another image"),
        pytest.raises(ValueError, match="it is not reproduced"),
    ):
        builder.main(
            [
                "--mode",
                "reproduce",
                "--lock",
                str(declared_path),
                "--source",
                str(source),
                "--inputs",
                str(inputs),
                "--output",
                str(tmp_path / "differs"),
            ]
        )
    assert not (tmp_path / "differs").exists()


@pytest.mark.parametrize(
    ("exit_code", "message"),
    [
        (44, "the container's toolchain is not the official config's: pahole"),
        (45, "olddefconfig changed the official config: lost"),
    ],
)
def test_an_in_container_refusal_names_its_cause_and_writes_no_record(
    builder, tmp_path, keys, exit_code, message
):
    source, inputs, lock = _sources(builder, tmp_path, ready_lock(builder, tmp_path))
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock))
    refusal = "pahole" if exit_code == 44 else "lost ['x']"
    with pytest.raises(ValueError, match=re.escape(message)):
        _record(
            builder,
            tmp_path,
            lock_path,
            source,
            inputs,
            keys["alpha"],
            "record-x",
            _Docker(exit_code=exit_code, refusal=refusal),
        )
    assert not (tmp_path / "record-x").exists()
    assert not list(tmp_path.glob("kernel-reproduction-*"))


def test_a_failed_post_build_check_writes_no_record(builder, tmp_path, keys):
    source, inputs, lock = _sources(builder, tmp_path, ready_lock(builder, tmp_path))
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="kernel.release is '7.0.12'"):
        _record(
            builder,
            tmp_path,
            lock_path,
            source,
            inputs,
            keys["alpha"],
            "record-y",
            _Docker(release="7.0.12"),
        )
    assert not (tmp_path / "record-y").exists()


def test_inputs_and_sources_are_checked_before_any_container(builder, tmp_path, keys):
    source, inputs, lock = _sources(builder, tmp_path, ready_lock(builder, tmp_path))
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock))
    cases = (
        (lambda: (inputs / "config").write_text("other\n"), "config_sha256"),
        (
            lambda: (inputs / "module-cert.der").write_bytes(b"\x30other"),
            "signing_cert_sha256",
        ),
        (lambda: (inputs / "module-cert.pem").write_text("x"), "certificate-only PEM"),
        (
            lambda: (source / "linux_7.0.0.orig.tar.gz").write_text("tampered"),
            "differs from its locked sha256",
        ),
    )
    for mutate, message in cases:
        saved = {
            path: path.read_bytes() for path in [*inputs.iterdir(), *source.iterdir()]
        }
        mutate()
        with pytest.raises(ValueError, match=message):
            _record(
                builder,
                tmp_path,
                lock_path,
                source,
                inputs,
                keys["alpha"],
                "rec",
                _Docker(),
            )
        for path, data in saved.items():
            path.write_bytes(data)
    # tool_versions that differ from the official config refuse before any container.
    broken = _mutated(lock, ("tool_versions", "pahole", "CONFIG_PAHOLE_VERSION"), "130")
    lock_path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="differs from the official config's record"):
        _record(
            builder,
            tmp_path,
            lock_path,
            source,
            inputs,
            keys["alpha"],
            "rec",
            _Docker(),
        )
    assert not (tmp_path / "rec").exists()


# --- --mode inputs -----------------------------------------------------------------------------


def _deb(path: Path, files: dict[str, bytes]) -> Path:
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as tar:
        for name, payload in files.items():
            info = tarfile.TarInfo("./" + name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    members = [
        ("debian-binary", b"2.0\n"),
        ("control.tar", b""),
        ("data.tar", data.getvalue()),
    ]
    blob = b"!<arch>\n"
    for name, payload in members:
        header = (
            f"{name:<16}{0:<12}{0:<6}{0:<6}{100644:<8}{len(payload):<10}`\n".encode()
        )
        blob += header + payload + (b"\n" if len(payload) % 2 else b"")
    path.write_bytes(blob)
    return path


def _inputs_world(
    tmp_path: Path, line: str = CPU_LINE, *, system_map: str | None = None
):
    vmlinux, real_map = synthetic_vmlinux(line)
    image = b"MZ" + b"\0" * 64 + gzip.compress(vmlinux, mtime=0)
    modules = _deb(
        tmp_path / "modules.deb",
        {
            f"boot/config-{line}": official_config(line).encode(),
            f"boot/System.map-{line}": (
                system_map if system_map is not None else real_map
            ).encode(),
            "lib/modules/x/kernel/a.ko": b"module",
        },
    )
    image_deb = _deb(tmp_path / "image.deb", {f"boot/vmlinuz-{line}": image})
    srctree = tmp_path / "src"
    (srctree / "scripts").mkdir(parents=True)
    (srctree / "scripts/extract-vmlinux").write_text(
        "#!/bin/sh\n"
        'exec python3 -c \'import gzip, sys; data = open(sys.argv[1], "rb").read(); '
        'sys.stdout.buffer.write(gzip.decompress(data[data.find(b"\\x1f\\x8b\\x08"):]))\' "$1"\n'
    )
    return modules, image_deb, srctree


def test_the_input_step_writes_the_certificate_its_digest_and_pem(builder, tmp_path):
    modules, image, srctree = _inputs_world(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    output = tmp_path / "output"
    before = {
        path for path in tmp_path.rglob("*") if not str(path).startswith(str(output))
    }
    record = builder.inner_inputs(CPU_LINE, modules, image, srctree, output, work=work)
    digest = hashlib.sha256(CERTIFICATE).hexdigest()
    assert record["signing_cert_sha256"] == digest
    assert (
        record["config_sha256"]
        == hashlib.sha256(official_config(CPU_LINE).encode()).hexdigest()
    )
    assert (output / "module-cert.der").read_bytes() == CERTIFICATE
    assert (output / "module-cert.der.sha256").read_text() == digest + "\n"
    pem = (output / "module-cert.pem").read_text()
    assert pem.startswith("-----BEGIN CERTIFICATE-----\n") and pem.endswith(
        "-----END CERTIFICATE-----\n"
    )
    assert base64.b64decode("".join(pem.splitlines()[1:-1])) == CERTIFICATE
    assert (output / "config").read_text() == official_config(CPU_LINE)
    assert sorted(item.name for item in output.iterdir()) == [
        "System.map",
        "config",
        "kernel-inputs.json",
        "module-cert.der",
        "module-cert.der.sha256",
        "module-cert.pem",
    ]
    # Outside the output directory only the scratch copy of the image appears (the container's
    # /build); the debs and the source tree are untouched.
    after = {
        path for path in tmp_path.rglob("*") if not str(path).startswith(str(output))
    }
    assert after - before == {work / f"vmlinuz-{CPU_LINE}"}


@pytest.mark.parametrize("symbol", ["system_certificate_list", "module_cert_size"])
def test_the_input_step_refuses_a_missing_certificate_symbol(builder, tmp_path, symbol):
    _vmlinux, real_map = synthetic_vmlinux(CPU_LINE)
    broken = "\n".join(
        line for line in real_map.splitlines() if not line.endswith(symbol)
    )
    modules, image, srctree = _inputs_world(tmp_path, system_map=broken)
    (tmp_path / "work").mkdir()
    with pytest.raises(ValueError, match=f"System.map names {symbol} 0 times"):
        builder.inner_inputs(
            CPU_LINE,
            modules,
            image,
            srctree,
            tmp_path / "output",
            work=tmp_path / "work",
        )
    assert not (tmp_path / "output").exists()


def test_the_input_mode_runs_offline_and_publishes_only_its_output(builder, tmp_path):
    lock = dict(
        undeclared_lock(CPU_LINE),
        container_image="registry.example/k@sha256:" + "3" * 64,
    )
    source, _inputs, lock = _sources(builder, tmp_path, lock)
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock))
    modules, image, _srctree = _inputs_world(tmp_path)
    runs = []

    def run(argv, **kwargs):
        runs.append(argv)
        output = next(
            Path(token.split(",")[1].removeprefix("src="))
            for token in argv
            if token.endswith(",dst=/output")
        )
        (output / "module-cert.der").write_bytes(CERTIFICATE)
        return subprocess.CompletedProcess(argv, 0)

    with patch.object(builder.subprocess, "run", run):
        builder.main(
            [
                "--mode",
                "inputs",
                "--lock",
                str(lock_path),
                "--source",
                str(source),
                "--modules-deb",
                str(modules),
                "--image-deb",
                str(image),
                "--output",
                str(tmp_path / "inputs-out"),
            ]
        )
    (argv,) = runs
    assert argv[:5] == ["docker", "run", "--rm", "--pull=never", "--network=none"]
    for target in ("/input", "/debs/modules.deb", "/debs/image.deb", "/chutes/recipe"):
        assert any(token.endswith(f",dst={target},readonly") for token in argv), target
    assert "--inner inputs" in argv[-1] and "|| exit 46" in argv[-1]
    assert [item.name for item in (tmp_path / "inputs-out").iterdir()] == [
        "module-cert.der"
    ]
    assert not list(tmp_path.glob("kernel-inputs-*"))


# --- the build containers ------------------------------------------------------------------------

DOCKERFILES = {
    CPU_LINE: (
        KERNEL / "Dockerfile.kernel-7.0.0-30",
        "20260913T000000Z",
        "resolute resolute-updates resolute-security",
        ["gcc", "gcc-15"],
        ["rustc"],
        # + the build-host tools the official config needs (openssl: ML-DSA; libdw-dev:
        # gendwarfksyms; gawk: modules.builtin.ranges)
        ["binutils", "dwarves", "rust-src", "bindgen", "openssl", "libdw-dev", "gawk"],
        # pulled in by the pinned rustc 1.93.1ubuntu1 (the versioned compiler)
        ["rustc-1.93"],
    ),
    HWE_LINE: (
        KERNEL / "Dockerfile.kernel-hwe-7.0.0-28",
        "20260723T000000Z",
        "noble noble-updates noble-security",
        ["gcc-13"],
        ["rustc-1.91"],
        # + libdw-dev (gendwarfksyms) and gawk (modules.builtin.ranges)
        ["binutils", "dwarves", "rust-1.91-src", "bindgen-0.65", "libdw-dev", "gawk"],
        # pulled in by bindgen-0.65 (rustc >= 1.72 -> noble's default rustc -> gcc)
        ["gcc", "rustc"],
    ),
}


@pytest.mark.parametrize("line", [CPU_LINE, HWE_LINE])
def test_the_kernel_dockerfiles_are_pinned_offline_recipes(builder, line):
    path, snapshot, suites, gccs, rustcs, others, pulled = DOCKERFILES[line]
    assert builder.LINES[line]["dockerfile"] == path.name
    text = path.read_text()
    froms = re.findall(r"^FROM (.+)$", text, re.M)
    if line == CPU_LINE:
        assert froms == [
            "ubuntu:26.04@sha256:da6fc2be547864451aa253836dd926da33623312df4a9a243e35dc877c378a78"
        ]
    else:
        # The noble base is a build-step input, refused unless it is a digest.
        assert froms == ["${BASE_IMAGE}"]
        assert re.search(r"ubuntu:24\.04@sha256:\?{64}\) ;;", text)
        assert "build argument BASE_IMAGE must be ubuntu:24.04@sha256:<64 hex>" in text
    assert f"ARG SNAPSHOT={snapshot}" in text
    assert "URIs: http://snapshot.ubuntu.com/ubuntu/%s" in text
    assert f"Suites: {suites}" in text
    for host in (
        "archive.ubuntu.com",
        "security.ubuntu.com",
        "ports.ubuntu.com",
        "ppa:",
    ):
        assert host not in text
    assert text.index("rm -f /etc/apt/sources.list") < text.index("apt-get update")
    assert text.count("apt-get update") == 1
    packages = re.findall(r'"([a-z0-9+.-]+)=\$\{([A-Z0-9_]+)\}"', text)
    names = [name for name, _arg in packages]
    joined = text.replace("\\\n", " ")
    (required,) = re.findall(r"for required in ([A-Z0-9_ ]+); do", joined)
    for _name, arg in packages:
        # Each version is a required build argument without a default.
        assert re.search(rf"^ARG {arg}$", text, re.M), arg
        assert arg in required.split(), arg
    # The five tool_versions packages, libcrypto and the decompressors.
    for name in [
        *gccs,
        *rustcs,
        *others,
        "libssl-dev",
        "zstd",
        "xz-utils",
        "bzip2",
        "lz4",
        "lzop",
    ]:
        assert name in names, name
    # No gcc or rustc package is installed other than the tool_versions ones and the ones their
    # own dependencies pull in.
    compilers = [
        name for name in names if re.fullmatch(r"gcc(-[0-9]+)?|rustc(-[0-9.]+)?", name)
    ]
    assert compilers == [*gccs, *rustcs]
    assert (
        f'if [ "$installed" != "{" ".join(sorted([*gccs, *rustcs, *pulled]))} " ]'
        in text
    )
    # kbuild's HOSTCC = gcc and HOSTRUSTC = rustc resolve to the tool_versions compilers.
    if line == HWE_LINE:
        assert "ln -s /usr/bin/gcc-13 /usr/local/bin/gcc" in text
        assert "ln -s /usr/bin/rustc-1.91 /usr/local/bin/rustc" in text
        assert "x86_64-linux-gnu-gcc-13" in text
    else:
        assert (
            'test "$(readlink -f "$(command -v gcc)")" = '
            '"$(readlink -f "$(command -v x86_64-linux-gnu-gcc)")"' in text
        )
        assert 'test "$(command -v rustc)" = /usr/bin/rustc' in text
    assert "--no-install-recommends" in text
    other_snapshot = DOCKERFILES[HWE_LINE if line == CPU_LINE else CPU_LINE][1]
    assert other_snapshot not in text


# --- the image build: the common role's managed kernel replacement -----------------------------


def _environment() -> Environment:
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = lambda value: (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"true", "yes", "1"}
    )
    environment.filters["regex_replace"] = lambda value, pattern, replacement: re.sub(
        pattern, replacement, value
    )
    environment.filters["from_json"] = json.loads
    environment.tests["match"] = (
        lambda value, pattern: re.match(pattern, str(value)) is not None
    )
    environment.globals["lookup"] = (
        lambda kind, path: Path(path).read_text().rstrip("\n")
    )
    return environment


def _replacement() -> dict:
    tasks = yaml.safe_load((GUEST / "roles/common/tasks/system.yml").read_text())
    (block,) = [
        task
        for task in tasks
        if task.get("name", "").startswith("Replace the managed guest kernel")
    ]
    return block


def _class_variables(kind: str, **extra) -> dict:
    variables = {
        "cpu": {
            "cpu_only": True,
            "ubuntu_major": "26",
            "guest_native_kernel_release": CPU_LINE,
            "guest_kernel_lock_path": str(LOCKS[CPU_LINE]),
        },
        # The GPU classes take the 26.04 line's
        # native kernel and its lock, as the CPU classes do.
        "gpu": {
            "cpu_only": False,
            "ubuntu_major": "26",
            "guest_native_kernel_release": CPU_LINE,
            "guest_kernel_lock_path": str(LOCKS[CPU_LINE]),
        },
    }[kind]
    return {"provider": "bare-metal", "chutes_byovm": False, **variables, **extra}


def _native(template: str, variables: dict):
    """The native value of a single-expression template (Ansible keeps a dict a dict)."""

    body = re.fullmatch(r"\s*\{\{(.*)\}\}\s*", template, re.S)
    assert body is not None, template
    return _environment().compile_expression(body.group(1))(**variables)


def _render_vars(block: dict, variables: dict, release: str) -> dict:
    """The block's vars over ``variables``, with the class kernel release as an explicit input.

    ``guest_kernel_release_of_class`` is the native release alone, so plain Jinja renders it too
    and it must be ``release``.
    """

    assert (
        _environment()
        .from_string(block["vars"]["guest_kernel_release_of_class"])
        .render(**variables)
        .strip()
        == release
    )
    rendered = dict(variables, guest_kernel_release_of_class=release)
    for name in (
        "guest_kernel_locked_image",
        "guest_kernel_diverted_image",
    ):
        rendered[name] = (
            _environment().from_string(block["vars"][name]).render(**rendered).strip()
        )
    rendered["guest_kernel_lock"] = _native(
        block["vars"]["guest_kernel_lock"], rendered
    )
    return rendered


def _evaluate(expression: str, variables: dict) -> bool:
    return bool(_environment().compile_expression(expression)(**variables))


@pytest.mark.parametrize(
    ("kind", "extra", "applies"),
    [
        ("cpu", {}, True),
        ("gpu", {}, True),
        ("cpu", {"provider": "gcp"}, False),
        ("gpu", {"chutes_byovm": True}, False),
        ("cpu", {"chutes_byovm": "true"}, False),
    ],
)
def test_only_managed_bare_metal_builds_replace_the_kernel(kind, extra, applies):
    block = _replacement()
    variables = _class_variables(kind, **extra)
    assert (
        all(_evaluate(condition, variables) for condition in block["when"]) is applies
    )


@pytest.mark.parametrize(("kind", "line"), [("cpu", CPU_LINE), ("gpu", CPU_LINE)])
def test_the_replacement_follows_the_class_lock_and_refuses_while_undeclared(
    kind, line, tmp_path
):
    block = _replacement()
    rendered = _render_vars(
        block, _class_variables(kind, guest_kernel_bzimage_src="/x/vmlinuz"), line
    )
    assert rendered["guest_kernel_lock"]["line"] == line
    tasks = {task["name"]: task for task in block["block"]}
    (require,) = [
        task
        for name, task in tasks.items()
        if name.startswith("Require the class's declared")
    ]
    that = require["ansible.builtin.assert"]["that"]
    # The committed, declared lock admits the managed build once its reproduced bzImage is
    # supplied; its undeclared form refuses it.
    declared = committed_lock(line)
    assert rendered["guest_kernel_lock"] == declared
    assert declared["status"] == "declared"
    good = dict(rendered, guest_kernel_lock=declared)
    assert all(_evaluate(expression, good) for expression in that)
    undeclared = dict(rendered, guest_kernel_lock=undeclared_lock(line))
    assert not all(_evaluate(expression, undeclared) for expression in that)
    for broken in (
        dict(good, guest_kernel_bzimage_src=""),
        dict(
            good,
            guest_kernel_lock=dict(
                declared, line=CPU_LINE if line == HWE_LINE else HWE_LINE
            ),
        ),
        dict(good, guest_kernel_lock=dict(declared, expected_sha256="not-declared")),
    ):
        assert not all(_evaluate(expression, broken) for expression in that)
    # The staged bzImage's digest must be the declared one before anything is diverted.
    (digest,) = [
        task
        for name, task in tasks.items()
        if name.startswith("Require the staged bzImage")
    ]
    check = digest["ansible.builtin.assert"]["that"]
    ok = dict(
        good,
        guest_kernel_staged={
            "stat": {"exists": True, "checksum": DECLARED[line]["expected_sha256"]}
        },
    )
    assert all(_evaluate(expression, ok) for expression in check)
    mismatched = dict(
        good, guest_kernel_staged={"stat": {"exists": True, "checksum": "6" * 64}}
    )
    assert not all(_evaluate(expression, mismatched) for expression in check)


def test_the_official_image_is_diverted_outside_boot_after_the_digest_check():
    block = _replacement()
    names = [task["name"] for task in block["block"]]
    order = [
        next(index for index, name in enumerate(names) if name.startswith(prefix))
        for prefix in (
            "Require the class's declared",
            "Stage the locked bzImage",
            "Require the staged bzImage",
            "Divert the official kernel image",
            "Install the locked bzImage",
        )
    ]
    assert order == sorted(order)
    rendered = _render_vars(block, _class_variables("cpu"), CPU_LINE)
    divert = block["block"][order[3]]["ansible.builtin.command"]["argv"]
    environment = _environment()
    argv = [environment.from_string(item).render(**rendered) for item in divert]
    assert argv == [
        "dpkg-divert",
        "--rename",
        "--divert",
        f"/usr/lib/chutes/kernel-diverted/vmlinuz-{CPU_LINE}",
        f"/boot/vmlinuz-{CPU_LINE}",
    ]
    # Outside /boot, so the export's exact release copy and any /boot/vmlinuz-* glob never see it.
    assert not argv[3].startswith("/boot/")
    install = block["block"][order[4]]["ansible.builtin.copy"]
    assert install["remote_src"] is True
    assert (
        environment.from_string(install["dest"]).render(**rendered)
        == f"/boot/vmlinuz-{CPU_LINE}"
    )
    # The class's release is the dm-verity export's (the same rule in both roles).
    from tests.unit.test_cmdline_hardening_contract import _dm_verity_task

    export_rule = _dm_verity_task("Determine TEE provider")["ansible.builtin.set_fact"][
        "dmv_kernel_release"
    ]
    assert " ".join(block["vars"]["guest_kernel_release_of_class"].split()) == " ".join(
        export_rule.split()
    )


def test_the_lock_variables_name_the_26_04_line_and_no_gpu_pin_names_the_hwe_line():
    """The shared defaults and the GPU locks name the 7.0.0-56.56 line's lock (vars/cpu-release.yml's
    is tested with the CPU class lock, test_cpu_build_input_lock.py); no GPU lock names the
    7.0.0-28.28 HWE line, its 24.04 tokens or the 20260723 snapshot.
    """

    shared = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())
    assert shared["guest_kernel_lock_path"] == (
        "{{ playbook_dir }}/../../../guest-tools/build-inputs/kernel-7.0.0-56.56.json"
    )
    assert shared["guest_kernel_bzimage_src"] == ""
    for name in ("gpu-1.15.0.json", "gpu-snp-1.15.0.json"):
        text = (BUILD_INPUTS / name).read_text()
        for token in (
            "7.0.0-28",
            "kernel-hwe",
            "20260723T",
            "24.04",
            "noble",
            "ubuntu2404",
        ):
            assert token not in text, (name, token)
        assert (
            "source-built:guest-tools/build-inputs/kernel-7.0.0-56.56.json" in text
        ), name


@pytest.mark.parametrize(
    ("lock_name", "line"),
    [
        (CPU_LOCK_NAME, GPU_LINE),
        ("gpu-1.15.0.json", GPU_LINE),
        ("gpu-snp-1.15.0.json", GPU_LINE),
    ],
)
def test_each_build_input_lock_names_its_line_kernel_lock(lock_name, line):
    sys.path.insert(0, str(ROOT / "guest-tools/scripts"))
    import reproduction_contract as contract

    document = json.loads((BUILD_INPUTS / lock_name).read_bytes())
    (entry,) = [
        item for item in document["inputs"] if item["name"] == "guest-kernel-build-lock"
    ]
    kernel = committed_lock(line)
    assert entry["sha256"] == contract.artifact_inputs_sha256(kernel)
    assert entry["url"] == f"source-built:guest-tools/build-inputs/{LOCKS[line].name}"
    # Declaring the kernel lock moves none of the build-input locks.
    declared = dict(
        kernel, status="declared", expected_sha256="7" * 64, records=[{"x": 1}]
    )
    assert contract.artifact_inputs_sha256(declared) == entry["sha256"]
    assert [item["name"] for item in document["inputs"]] == sorted(
        item["name"] for item in document["inputs"]
    )
