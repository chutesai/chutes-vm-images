"""Source guards over the ACPI-surrogate toolchain (the dump QEMU images and ``acpi.rs`` need Rust
and Docker to build; chutesai/chutes-tdx-measure's CI builds them, these guards read the text).

``acpi.rs`` replaces each named surrogate mode with a fixed ``pci-bar-stub`` layout carrying
pci-testdev's identity, so the dumped tables match the modes' captured layouts.
"""

import ast
import hashlib
import re
from pathlib import Path

import pytest
from chutes.guest.gpu_launch import (
    PLATFORM_ACPI_SURROGATE_GPU_MODES,
    PLATFORM_ACPI_SURROGATE_NVSWITCH_MODES,
)

ROOT = Path(__file__).resolve().parents[2]
MEASURE = ROOT / "guest-tools/tdx-measure"
DOCKERFILE = MEASURE / "Dockerfile.qemu-acpi-dump"
SNP_DOCKERFILE = MEASURE / "Dockerfile.qemu-acpi-dump-snp"
BAR_STUB_C = MEASURE / "pci-bar-stub.c"
ACPI_RS = MEASURE / "src/acpi.rs"
GPU_LAUNCH = ROOT / "host-tools/scripts/chutes/guest/gpu_launch.py"
# The pinned capture table: BAR0/BAR4 of each mode in
# MiB (BAR2 is the membar aperture of the signed shape; p64 = 64-bit prefetchable, m64 = 64-bit
# non-prefetchable); no mode models an I/O BAR or an expansion ROM.
CAPTURE_TABLE = {
    "x-rtxpro6000se": {0: (64, "p64"), 4: (32, "p64")},
    "x-h200": {0: (16, "p64"), 4: (32, "p64")},
    "x-nvswitch-ls10": {0: (32, "m64")},
}
LAYOUT_COMMENTS = {
    "x-rtxpro6000se": "BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR",
    "x-h200": "BAR0 16 MiB p64, BAR4 32 MiB p64, no I/O BAR",
    "x-nvswitch-ls10": "BAR0 32 MiB m64, no I/O BAR",
}
GPU_FORMS = {"x-rtxpro6000se", "x-h200"}
SWITCH_FORMS = {"x-nvswitch-ls10"}
# The git blob id of the vendored pci-bar-stub.c.
BAR_STUB_BLOB = "479ca31309429dd5126416d797a4f59ea76289bb"
# pci-testdev's identity (QEMU hw/misc/pci-testdev.c: PCI_VENDOR_ID_REDHAT,
# PCI_DEVICE_ID_REDHAT_TEST, PCI_CLASS_OTHERS): the presets keep it, so the dumped tables do not move.
PCI_TESTDEV_IDENTITY = "vendor=0x1b36,device=0x0005,class=0x00ff"


def _rust_source() -> str:
    text = ACPI_RS.read_text(encoding="utf-8")
    return text[: text.index("#[cfg(test)]")]


def _rust_tests() -> str:
    text = ACPI_RS.read_text(encoding="utf-8")
    return text[text.index("#[cfg(test)]") :]


def _instructions(path: Path) -> str:
    return "".join(
        line + "\n"
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )


def _gpu_presets() -> dict[str, tuple[str, str]]:
    source = _rust_source()
    (table,) = re.findall(
        r"const PRESET_GPU_MODES: \[\(&str, &str, &str\); 2\] = \[\n(.*?)\n\];",
        source,
        re.S,
    )
    rows = re.findall(r'\("(x-[a-z0-9-]+)", "([^"]+)", "([^"]+)"\),', table)
    assert len(rows) == 2, table
    return {mode: (bar0, bar4) for mode, bar0, bar4 in rows}


def _layout(bars: str) -> dict[int, tuple[int, str]]:
    """``<index>:<MiB>M:<kind>`` entries, ``;``-separated, as ``{index: (MiB, kind)}``."""

    layout = {}
    for entry in bars.split(";"):
        index, size, kind = entry.split(":")
        assert size.endswith("M") and int(index) not in layout, entry
        layout[int(index)] = (int(size[:-1]), kind)
    return layout


def _preset_layouts() -> dict[str, dict[int, tuple[int, str]]]:
    source = _rust_source()
    layouts = {
        mode: _layout(f"{bar0};{bar4}") for mode, (bar0, bar4) in _gpu_presets().items()
    }
    (switch,) = re.findall(r'const PRESET_NVSWITCH_MODE: &str = "([^"]+)";', source)
    (switch_bars,) = re.findall(
        r'const PRESET_NVSWITCH_BARS: &str = "([^"]+)";', source
    )
    layouts[switch] = _layout(switch_bars)
    return layouts


def test_neither_dump_image_patches_pci_testdev_and_both_build_the_stub():
    data = BAR_STUB_C.read_bytes()
    blob = hashlib.sha1(  # nosec B324 - git's object id, compared with the pinned one
        b"blob %d\0" % len(data) + data
    ).hexdigest()
    assert blob == BAR_STUB_BLOB
    meson = "printf \"\\nsystem_ss.add(files('pci-bar-stub.c'))\\n\" >> /qemu-source/hw/misc/meson.build"
    for dockerfile in (DOCKERFILE, SNP_DOCKERFILE):
        instructions = _instructions(dockerfile)
        assert "pci-testdev" not in instructions, dockerfile.name
        assert instructions.count(meson) == 1, dockerfile.name
        assert "/qemu-source/hw/misc/pci-bar-stub.c" in instructions, dockerfile.name
    # The TDX image builds the stub into QEMU 10.1 and later (the QOM interfaces it uses).
    tdx = _instructions(DOCKERFILE)
    assert "COPY pci-bar-stub.c /pci-bar-stub.c\n" in tdx
    assert (
        "RUN if [ \"$(awk -F. '{ print $1 * 1000 + $2 }' /qemu-source/VERSION)\" -ge 10001 ]; then \\\n"
        in tdx
    )
    # The SEV-SNP image copies it with the checked source files and always builds it.
    snp = _instructions(SNP_DOCKERFILE)
    assert (
        "COPY ${QEMU_DSC} ${QEMU_ORIG} ${QEMU_DEBIAN} pci-bar-stub.c /qemu-src/\n"
        in snp
    )
    assert (
        "    install -m 0644 /qemu-src/pci-bar-stub.c /qemu-source/hw/misc/pci-bar-stub.c; \\\n"
        in snp
    )
    # tdx-measure embeds the same file and stages it beside the TDX Dockerfile.
    source = _rust_source()
    assert 'const PCI_BAR_STUB_C: &str = include_str!("../pci-bar-stub.c");' in source
    assert (
        'fs_err::write(build_ctx.path().join("pci-bar-stub.c"), PCI_BAR_STUB_C)?;'
        in source
    )


def test_the_stub_registers_memory_bars_only_with_the_flags_of_their_kind():
    text = BAR_STUB_C.read_text(encoding="utf-8")
    realize = text[text.index("static void pci_bar_stub_realize(") :]
    realize = realize[: realize.index("\n}\n")]
    # m = non-prefetchable, p = prefetchable; 32/64 = the address width; never an I/O BAR.
    assert "uint8_t attr = PCI_BASE_ADDRESS_SPACE_MEMORY;" in realize
    assert (
        'if (strstr(type, "64")) {\n            attr |= PCI_BASE_ADDRESS_MEM_TYPE_64;'
        in (realize)
    )
    assert (
        "if (type[0] == 'p' || type[0] == 'P') {\n"
        "            attr |= PCI_BASE_ADDRESS_MEM_PREFETCH;"
    ) in realize
    assert "PCI_BASE_ADDRESS_SPACE_IO" not in text
    assert "pci_register_bar(pdev, idx, attr, &s->mr[idx]);" in realize
    # Unbacked: no-op MMIO, so a large BAR costs no host memory.
    assert "memory_region_init_io(&s->mr[idx]" in realize
    assert "memory_region_init_ram" not in text
    # Identity from the instance properties.
    for setter in (
        "pci_config_set_vendor_id(pdev->config, s->vendor);",
        "pci_config_set_device_id(pdev->config, s->device);",
        "pci_config_set_class(pdev->config, s->class_id);",
    ):
        assert setter in realize


def test_each_mode_is_defined_exactly_once():
    source = _rust_source()
    assert set(_preset_layouts()) == set(CAPTURE_TABLE)
    for mode in CAPTURE_TABLE:
        assert source.count(f'"{mode}"') == 1, mode


@pytest.mark.parametrize("mode", sorted(CAPTURE_TABLE))
def test_each_mode_stands_for_exactly_its_captured_bars(mode):
    assert _preset_layouts()[mode] == CAPTURE_TABLE[mode]
    source = _rust_source()
    assert f'const PRESET_IDENTITY: &str = "{PCI_TESTDEV_IDENTITY}";' in source
    if mode in GPU_FORMS:
        # BAR2 is the shape's membar, 64-bit prefetchable, between BAR0 and BAR4.
        assert (
            '"{BAR_STUB},bus={bus},addr={addr},bars={bar0};2:{membar_mib}M:p64;{bar4},\\\n'
            '             {PRESET_IDENTITY}"' in source
        )
    else:
        assert (
            '"{BAR_STUB},bus={bus},addr={addr},bars={PRESET_NVSWITCH_BARS},{PRESET_IDENTITY}"'
            in source
        )


def test_a_preset_takes_exactly_one_mode_and_a_switch_takes_no_membar():
    source = _rust_source()
    # The exact property sets: one GPU mode with its membar; the switch without one.
    assert "const PRESET_GPU_FIELDS: usize = 6;" in source
    assert "const PRESET_NVSWITCH_FIELDS: usize = 5;" in source
    assert '&["membar", "membar-backed", mode, "bus", "addr"]' in source
    assert '&["membar-backed", PRESET_NVSWITCH_MODE, "bus", "addr"]' in source
    assert 'qemu_device_field(surrogate, "membar-backed") == Some("off")' in source
    # tdx-measure's own tests refuse two modes and a switch with a membar.
    tests = _rust_tests()
    for refused in (
        "pci-testdev,membar=262144M,x-h200=on,x-rtxpro6000se=on,bus=rp9,addr=0x0",
        "pci-testdev,membar=32M,membar-backed=off,x-nvswitch-ls10=on,bus=rp9,addr=0x0",
        "pci-testdev,membar-backed=off,x-nvswitch-ls10=on,x-h200=on,bus=rp9,addr=0x0",
    ):
        assert f'"{refused}",' in tests, refused


def test_acpi_rs_accepts_exactly_the_presets_and_the_bar_stub():
    source = _rust_source()
    assert set(re.findall(r"(?<![A-Za-z0-9_])x-[a-z0-9-]+", source)) == set(
        CAPTURE_TABLE
    )
    assert set(_gpu_presets()) == GPU_FORMS
    assert 'const PRESET_NVSWITCH_MODE: &str = "x-nvswitch-ls10";' in source
    assert 'const BAR_STUB: &str = "pci-bar-stub";' in source
    # acpi.rs keeps each of these rules, and its bail text names the stub and both preset forms.
    for rule in (
        "qemu.acpi_devices must align one-for-one with qemu.devices",
        "qemu.acpi_devices may not alter a non-VFIO device",
        "VFIO ACPI surrogate must preserve the exact {field}",
        "VFIO ACPI surrogate must not carry host or iommufd authority",
        "qemu.acpi_devices requires at least one VFIO replacement",
        "VFIO ACPI surrogate membar must be positive MiB",
        "one {BAR_STUB} (bus, addr, bars",
        "the GPU form",
        "the NVSwitch form",
    ):
        assert rule in source, rule


def test_the_python_tables_use_only_the_patched_modes():
    assert PLATFORM_ACPI_SURROGATE_GPU_MODES == {
        "b200-8gpu": "x-rtxpro6000se",
        "b300-8gpu": "x-rtxpro6000se",
        "h200-8gpu": "x-h200",
        "rtxpro6000se-8gpu-008": "x-rtxpro6000se",
        # The same GPU on a board of another maker.
        "rtxpro6000-8gpu": "x-rtxpro6000se",
        # The SEV-SNP RTX PRO 6000 profile.
        "rtxpro6000-snp-8gpu": "x-rtxpro6000se",
        # The five inactive tenancy profiles' tiles.
        "b200-8gpu-part": "x-rtxpro6000se",
        "b200-8gpu-spt": "x-rtxpro6000se",
        "b300-8gpu-part": "x-rtxpro6000se",
        "b300-8gpu-spt": "x-rtxpro6000se",
        "h200-8gpu-spt": "x-h200",
    }
    assert PLATFORM_ACPI_SURROGATE_NVSWITCH_MODES == {"h200-8gpu": "x-nvswitch-ls10"}
    assert set(PLATFORM_ACPI_SURROGATE_GPU_MODES.values()) <= GPU_FORMS
    assert set(PLATFORM_ACPI_SURROGATE_NVSWITCH_MODES.values()) <= SWITCH_FORMS
    assert GPU_FORMS | SWITCH_FORMS == set(CAPTURE_TABLE)


def test_each_table_entry_comments_its_captured_layout_and_source():
    source = GPU_LAUNCH.read_text(encoding="utf-8")
    lines = source.splitlines()
    tables = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id
        in {
            "PLATFORM_ACPI_SURROGATE_GPU_MODES",
            "PLATFORM_ACPI_SURROGATE_NVSWITCH_MODES",
        }
    ]
    assert len(tables) == 2
    checked = 0
    for node in tables:
        for key, value in zip(node.value.keys, node.value.values, strict=True):
            comments = []
            row = key.lineno - 2
            while lines[row].strip().startswith("#"):
                comments.insert(0, lines[row].strip())
                row -= 1
            assert comments[0] == f"# layout: {LAYOUT_COMMENTS[value.value]}", key.value
            assert len(comments) == 2 and comments[1].startswith(
                "# source: "
            ), key.value
            checked += 1
    # Eleven GPU entries and one NVSwitch entry.
    assert checked == 12
