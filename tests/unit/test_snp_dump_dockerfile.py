"""The SEV-SNP dump image and tdx-measure's SEV-SNP dump mode (source guards: Rust is not built
here).

``Dockerfile.qemu-acpi-dump-snp`` builds only from the local, sha256-checked ``qemu-2604`` files on
a digest base; ``acpi.rs`` runs that image by digest with ``--pull=never`` and never builds it.
"""

from __future__ import annotations

import ast
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEASURE = ROOT / "guest-tools/tdx-measure"
SNP_DOCKERFILE = MEASURE / "Dockerfile.qemu-acpi-dump-snp"
TDX_DOCKERFILE = MEASURE / "Dockerfile.qemu-acpi-dump"
ACPI_RS = MEASURE / "src/acpi.rs"
LIB_RS = MEASURE / "src/lib.rs"
CLI_RS = MEASURE / "cli/src/main.rs"
# The TDX ACPI dump Dockerfile, pinned byte for byte.
TDX_DOCKERFILE_SHA256 = (
    "41f5372b45db43984bc9d7259c89ff6b0f19500a6f03ed03dd8bfbe5639bc6a7"
)

sys.path.insert(0, str(ROOT / "host-tools/scripts"))
from chutes.guest import snp_profiles  # noqa: E402


def _text() -> str:
    return SNP_DOCKERFILE.read_text()


def _snp_function() -> str:
    source = ACPI_RS.read_text()
    start = source.index("pub fn dump_snp_platform_tables(")
    return source[start : source.index("\n}\n", start)]


def test_the_hook_writes_the_three_served_blobs():
    text = _text()
    (snippet,) = re.findall(r"^ARG snp_tables_dump='(.*)'$", text, re.M)
    for blob in ("tables.table_data", "tables.rsdp", "tables.linker->cmd_blob"):
        assert blob in snippet
    names = re.findall(r"\\/output\\/([a-z-]+\.bin)", snippet)
    assert names == ["acpi-tables.bin", "rsdp.bin", "table-loader.bin"]
    assert "exit(0);" in snippet and "exit(1);" in snippet
    # The same anchor as the TDX twin's hook, here applied exactly once or the build dies.
    assert (
        "s/(acpi_build_update\\(void \\*build_opaque\\)[\\s\\S]*?acpi_build\\([^;]*;)/"
        '\\1\'"$snp_tables_dump"\'/s == 1 or die "acpi_build_update anchor changed\\n"'
    ) in text
    # The names tdx-measure reads and the driver folds are the hook's.
    source = ACPI_RS.read_text()
    for constant, name in (
        ("SNP_DUMP_TABLES", "acpi-tables.bin"),
        ("SNP_DUMP_RSDP", "rsdp.bin"),
        ("SNP_DUMP_LOADER", "table-loader.bin"),
    ):
        assert f'const {constant}: &str = "{name}";' in source
    sys.path.insert(0, str(ROOT / "guest-tools/scripts"))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dump_snp_platform_tables",
        ROOT / "guest-tools/scripts/snp-platform-tables.py",
    )
    driver = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(driver)
    assert sorted(driver.DUMP_FILES.values()) == sorted(names)


def test_the_only_source_mode_is_local_and_checked_before_unpacking():
    text = _text()
    for fetch in (
        "pull-lp-source",
        "pull-ppa-source",
        "apt-get source",
        "git clone",
        "ADD http",
        "QEMU_URL",
        "QEMU_SOURCE",
    ):
        assert fetch not in text, fetch
    # No download command (the configure line's --disable-curl names QEMU's block driver).
    assert not re.search(r"(?<![-\w])(curl|wget)\b", text)
    assert (
        "COPY ${QEMU_DSC} ${QEMU_ORIG} ${QEMU_DEBIAN} pci-bar-stub.c /qemu-src/" in text
    )
    check = text.index("sha256sum --check --strict /qemu-src/SHA256SUMS")
    version = text.index('grep -qx "Version: ${QEMU_PACKAGE_VERSION}"')
    unpack = text.index('dpkg-source -x "/qemu-src/${QEMU_DSC}" /qemu-source')
    stub = text.index("install -m 0644 /qemu-src/pci-bar-stub.c")
    assert text.index("COPY ${QEMU_DSC}") < check < version < unpack < stub
    for argument in (
        "QEMU_PACKAGE_VERSION",
        "QEMU_DSC",
        "QEMU_DSC_SHA256",
        "QEMU_ORIG",
        "QEMU_ORIG_SHA256",
        "QEMU_DEBIAN",
        "QEMU_DEBIAN_SHA256",
    ):
        # Required build arguments without a default (refused when empty).
        assert re.search(rf"^ARG {argument}$", text, re.M), argument
    assert "build argument ${required} is required" in text


def test_the_build_dependencies_come_from_the_snapshot_on_a_digest_base():
    text = _text()
    froms = re.findall(r"^FROM (.+)$", text, re.M)
    assert froms == [
        "ubuntu:26.04@sha256:"
        "da6fc2be547864451aa253836dd926da33623312df4a9a243e35dc877c378a78"
    ]
    assert re.search(r"^ARG SNAPSHOT=20260913T000000Z$", text, re.M)
    sources = text.index("rm -f /etc/apt/sources.list /etc/apt/sources.list.d/*")
    snapshot = text.index("URIs: http://snapshot.ubuntu.com/ubuntu/%s")
    update = text.index("apt-get update")
    assert sources < snapshot < update
    assert text.count("apt-get update") == 1
    assert "archive.ubuntu.com" not in text and "ppa:" not in text
    # QEMU's libfdt comes from the snapshot, never from a git fetch at configure time.
    assert re.search(r"^ {8}libfdt-dev \\$", text, re.M)
    assert not re.search(r"^ {8}git \\$", text, re.M)


def _dump_source_packages(script: str) -> dict[str, str]:
    text = (ROOT / "guest-tools/scripts" / script).read_text()
    (table,) = re.findall(r"^DUMP_SOURCE_PACKAGES = (\{.*?^\})", text, re.M | re.S)
    return ast.literal_eval(table)


def test_the_image_is_labelled_with_the_contracts_qemu_and_reused_verbatim():
    text = _text()
    assert 'LABEL org.chutes.qemu-package-version="${QEMU_PACKAGE_VERSION}"' in text
    assert 'const SNP_DUMP_QEMU_LABEL: &str = "org.chutes.qemu-package-version";' in (
        ACPI_RS.read_text()
    )
    # The image's QEMU is the one the driver dumps the SEV-SNP launch contract's package from.
    args = SNP_DOCKERFILE.with_name(SNP_DOCKERFILE.name + ".args").read_text()
    (built,) = re.findall(r"^QEMU_PACKAGE_VERSION=(.+)$", args, re.M)
    contracted = snp_profiles.load().qemu_package_version
    sources = _dump_source_packages("snp-platform-tables.py")
    assert built == sources.get(contracted, contracted)
    assert sources == _dump_source_packages("tdx-predict-measurements.py")
    # The stand-in device is the TDX twin's (pci-bar-stub.c, the same meson line; no pci-testdev
    # patch in either) and the configure options are the TDX twin's, byte for byte.
    tdx = TDX_DOCKERFILE.read_text()
    meson = "printf \"\\nsystem_ss.add(files('pci-bar-stub.c'))\\n\" >> /qemu-source/hw/misc/meson.build"
    assert meson in tdx and meson in text
    assert "pci-testdev" not in tdx and "pci-testdev" not in text
    start = tdx.index("RUN ./configure \\")
    end = tdx.index("--target-list=x86_64-softmmu", start) + len(
        "--target-list=x86_64-softmmu"
    )
    assert tdx[start:end] in text
    # The configure step continues with the build and drops the per-run build logs and meson
    # state (the image is reproducible).
    assert (
        "    --target-list=x86_64-softmmu && \\\n"
        "    make -j$(nproc) && \\\n"
        "    rm -rf build/config.log build/meson-logs build/meson-private build/.ninja_log "
        "build/.ninja_deps\n"
    ) in text
    assert "ENV PYTHONHASHSEED=0\n" in text
    assert text.rstrip().endswith('ENTRYPOINT ["build/qemu-system-x86_64"]')


def test_the_tdx_dump_dockerfile_is_pinned():
    assert (
        hashlib.sha256(TDX_DOCKERFILE.read_bytes()).hexdigest() == TDX_DOCKERFILE_SHA256
    )


def test_acpi_rs_runs_one_declared_image_and_never_builds_it():
    body = _snp_function()
    assert "if !is_declared_image(image)" in body
    assert 'cmd.args(["run", "--rm", "--pull=never", "--network=none"]);' in body
    assert "cmd.arg(image);" in body
    # The contract's QEMU version is passed explicitly and checked against the image label.
    assert "qemu_package_version: &str," in body
    assert "if labelled != qemu_package_version" in body
    for forbidden in (
        '"build"',
        "build_docker_image(",
        "qemu_pkg_for(",
        "--pull=always",
    ):
        assert forbidden not in body, forbidden
    assert 'if qemu.accel != "tcg"' in body
    source = ACPI_RS.read_text()
    # The SEV-SNP Dockerfile is never embedded (so never built) by tdx-measure.
    assert re.findall(r'include_str!\("([^"]+)"\)', source) == [
        "../Dockerfile.qemu-acpi-dump",
        "../pci-bar-stub.c",
    ]
    assert "Dockerfile.qemu-acpi-dump-snp" not in re.sub(
        r"//[^\n]*|///[^\n]*", "", source
    )
    declared = source[source.index("fn is_declared_image") :]
    assert '"@sha256:"' in declared[: declared.index("\n}\n")]
    assert "hex.len() == 64" in declared[: declared.index("\n}\n")]
    assert (
        "pub use acpi::{dump_snp_platform_tables, SnpPlatformDump};"
        in LIB_RS.read_text()
    )


def test_the_cli_exposes_the_dump_mode_without_a_build_path():
    cli = CLI_RS.read_text()
    for flag in ("snp_dump: Option<PathBuf>", "snp_dump_image: Option<String>"):
        assert flag in cli
    assert "snp_qemu_version: Option<String>" in cli
    start = cli.index("fn snp_dump(")
    body = cli[start : cli.index("\n}\n", start)]
    assert "--snp-dump requires --snp-dump-image" in body
    assert "--snp-dump requires --snp-qemu-version" in body
    assert "config.create_acpi_tables.is_some()" in body
    assert "dump_snp_platform_tables(&boot_config, image, version, dir)" in body
    assert "if let Some(dir) = cli.snp_dump.as_deref()" in cli
