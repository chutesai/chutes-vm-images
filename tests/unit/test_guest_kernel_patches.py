"""Source checks of the guest-kernel patches.

The nine patch files of each line are read as unified diffs: each touches only its named files and
functions, adds no ``EXPORT_SYMBOL``, header or structure, and makes exactly the change the patch
README names (K-A ... K-J). The kernel is not compiled here.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "guest-tools/kernel"
LINE_DIRS = ("patches/7.0.0-30.30", "patches/7.0.0-28.28-hwe")
BOARD = ROOT / "host-tools/scripts/chutes/guest/board-model.26.04.json"
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
CC = "cc_platform_has(CC_ATTR_GUEST_MEM_ENCRYPT)"


def _recipe():
    spec = importlib.util.spec_from_file_location(
        "kernel_build_recipe", KERNEL / "build-reproducible.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


RECIPE = _recipe()


def parse(text: str) -> list[dict]:
    """``[{path, hunks: [{header, lines: [(kind, text)]}]}]`` of a unified diff."""

    files: list[dict] = []
    lines = text.split("\n")
    index = 0
    while index < len(lines) and not (
        lines[index].startswith("--- ") and lines[index + 1].startswith("+++ ")
    ):
        index += 1
    while index < len(lines):
        line = lines[index]
        if line.startswith("--- "):
            old, new = line[4:], lines[index + 1][4:]
            assert old.startswith("a/") and new.startswith("b/"), (old, new)
            assert old[2:] == new[2:], "a patch renames or creates no file"
            files.append({"path": new[2:], "hunks": []})
            index += 2
            continue
        match = HUNK.match(line)
        if match:
            files[-1]["hunks"].append({"header": match.group(5), "lines": []})
        elif line[:1] in (" ", "+", "-"):
            files[-1]["hunks"][-1]["lines"].append((line[:1], line[1:]))
        index += 1
    return files


def patches(line_dir: str = LINE_DIRS[0]) -> dict[str, list[dict]]:
    directory = KERNEL / line_dir
    return {
        path.name: parse(path.read_text()) for path in sorted(directory.glob("*.patch"))
    }


def added(hunk: dict) -> list[str]:
    return [text for kind, text in hunk["lines"] if kind == "+"]


def removed(hunk: dict) -> list[str]:
    return [text for kind, text in hunk["lines"] if kind == "-"]


def new_side(hunk: dict) -> list[str]:
    return [text for kind, text in hunk["lines"] if kind in (" ", "+")]


def by_name(prefix: str) -> list[dict]:
    (name,) = [name for name in patches() if name.startswith(prefix)]
    return patches()[name]


def hunks_of(files: list[dict], path: str) -> list[dict]:
    (entry,) = [entry for entry in files if entry["path"] == path]
    return entry["hunks"]


def index_of(lines: list[str], needle: str) -> int:
    (position,) = [index for index, line in enumerate(lines) if needle in line]
    return position


# --- every patch ---------------------------------------------------------------------------------

# The functions each patch's function hunks name.
FUNCTIONS = {
    "0001": {"arch/x86/coco/tdx/tdx.c": ["virt_exception_user"]},
    "0002": {"arch/x86/coco/sev/vc-handle.c": ["vc_handle_vmmcall"]},
    "0003": {
        "arch/x86/coco/sev/vc-handle.c": [""],
        "arch/x86/coco/sev/vc-shared.c": ["vc_handle_cpuid_snp"],
    },
    "0004": {"arch/x86/kernel/kvmclock.c": ["kvmclock_init"]},
    "0005": {"arch/x86/coco/sev/vc-shared.c": ["vc_handle_rdtsc"]},
    "0006": {
        "arch/x86/kernel/kvm.c": [
            "kvm_guest_cpu_init",
            "kvm_guest_init",
            "kvm_guest_init",
            "kvm_guest_init",
        ]
    },
    "0007": {
        "drivers/acpi/acpica/exregion.c": ["", "acpi_ex_system_memory_space_handler"]
    },
    "0008": {"arch/x86/kernel/cpu/hypervisor.c": ["", "detect_hypervisor_vendor"]},
    "0009": {
        "arch/x86/kernel/hpet.c": ["", "hpet_late_init"],
        "arch/x86/kernel/quirks.c": ["", "ich_force_enable_hpet"],
        "drivers/pci/quirks.c": ["", "asus_hides_smbus_lpc_ich6_suspend"],
    },
}
# The include each non-function hunk may add (K-C's cache hunk adds code before
# ``#include "vc-shared.c"``, checked below).
ALLOWED_INCLUDES = {
    "0007": [
        "#ifdef CONFIG_X86",
        "#include <linux/cc_platform.h>",
        "#include <asm/e820/api.h>",
        "#endif",
    ],
    "0008": ["#include <linux/cc_platform.h>"],
    "0009": ["#include <linux/cc_platform.h>"],
}


def test_the_two_lines_carry_one_equal_set_the_recipe_names():
    cpu, hwe = (KERNEL / line_dir for line_dir in LINE_DIRS)
    names = sorted(path.name for path in cpu.iterdir())
    assert names == sorted(path.name for path in hwe.iterdir())
    for name in names:
        assert (cpu / name).read_bytes() == (hwe / name).read_bytes(), name
    patch_names = [name for name in names if name.endswith(".patch")]
    assert names == [*patch_names, "README.md"]
    for line in RECIPE.LINES:
        assert sorted(RECIPE.KERNEL_PATCHES[line]) == patch_names
    assert [name[:4] for name in patch_names] == sorted(FUNCTIONS)
    # K-A, K-B, K-C, K-D, K-E, K-G, K-H, K-I, K-J: one file each, in that order.
    assert [name.split("-")[2] for name in patch_names] == [
        "a",
        "b",
        "c",
        "d",
        "e",
        "g",
        "h",
        "i",
        "j",
    ]


@pytest.mark.parametrize("name", sorted(patches()))
def test_each_patch_touches_only_its_named_files_and_functions(name):
    files = patches()[name]
    assert [entry["path"] for entry in files] == list(
        RECIPE.KERNEL_PATCHES["7.0.0-30-generic"][name]
    )
    assert sorted(FUNCTIONS[name[:4]]) == sorted(entry["path"] for entry in files)
    for entry in files:
        headers = [hunk["header"] for hunk in entry["hunks"]]
        expected = FUNCTIONS[name[:4]][entry["path"]]
        assert len(headers) == len(expected), (entry["path"], headers)
        for header, function in zip(headers, expected):
            if function:
                assert re.search(rf"\b{function}\(", header), (header, function)
            else:
                assert header == "", header
        for hunk in entry["hunks"]:
            plus = added(hunk)
            assert not any("EXPORT_SYMBOL" in text for text in plus)
            assert not any(
                re.match(r"\s*(static\s+)?struct\s+\w+\s*\{", text) for text in plus
            )
            assert not any(
                re.match(r"\s*(typedef|union|enum)\b.*\{", text) for text in plus
            )
            if hunk["header"] == "" and name[:4] != "0003":
                # An include hunk adds exactly the allowed includes and nothing else.
                assert [text for text in plus if text.strip()] == ALLOWED_INCLUDES[
                    name[:4]
                ] or set(text for text in plus if text.strip()) <= set(
                    ALLOWED_INCLUDES[name[:4]]
                ), plus
                assert not removed(hunk)
    # No patch creates a file (no new header).
    assert "/dev/null" not in (KERNEL / LINE_DIRS[0] / name).read_text()


# --- K-A ... K-I ---------------------------------------------------------------------------------


def test_k_a_zeroes_the_user_mode_cpuid_path_without_a_hypercall():
    (hunk,) = hunks_of(by_name("0001"), "arch/x86/coco/tdx/tdx.c")
    assert removed(hunk) == ["\t\treturn handle_cpuid(regs, ve);"]
    plus = "\n".join(added(hunk))
    for register in ("ax", "bx", "cx", "dx"):
        assert f"regs->{register} = 0;" in plus
    assert "return ve_instr_len(ve);" in plus
    assert "__tdx_hypercall" not in plus.replace("without __tdx_hypercall()", "")
    side = new_side(hunk)
    assert index_of(side, "case EXIT_REASON_CPUID:") < index_of(side, "regs->ax = 0;")
    # Kernel mode keeps handle_cpuid: only virt_exception_user changes.
    assert "virt_exception_user" in hunk["header"]


def test_k_b_answers_eperm_before_any_ghcb_call_in_user_mode():
    (hunk,) = hunks_of(by_name("0002"), "arch/x86/coco/sev/vc-handle.c")
    assert not removed(hunk)
    side = new_side(hunk)
    guard = index_of(side, "if (user_mode(ctxt->regs)) {")
    assert side[guard + 1 : guard + 3] == [
        "\t\tctxt->regs->ax = -EPERM;",
        "\t\treturn ES_OK;",
    ]
    assert "-KVM_EPERM" in "\n".join(added(hunk))
    assert guard < index_of(side, "ghcb_set_rax(ghcb, ctxt->regs->ax);")
    assert "sev_es_ghcb_hv_call" not in "\n".join(added(hunk))


def _k_c() -> tuple[dict, dict]:
    files = by_name("0003")
    (cache,) = hunks_of(files, "arch/x86/coco/sev/vc-handle.c")
    (user,) = hunks_of(files, "arch/x86/coco/sev/vc-shared.c")
    return cache, user


def _functions(lines: list[str]) -> dict[str, list[str]]:
    """Top-level C function bodies of an added block, by name."""

    bodies: dict[str, list[str]] = {}
    current = None
    for text in lines:
        match = re.match(
            r"^(?:static\s+)?(?:int|void|bool)\s+(?:__init\s+)?(\w+)\(", text
        )
        if match:
            current = match.group(1)
            bodies[current] = []
            continue
        if current is not None:
            bodies[current].append(text)
            if text == "}":
                current = None
    return bodies


def test_k_c_user_cpuid_takes_no_run_time_host_input():
    cache, user = _k_c()
    block = added(cache)
    # The cache and its online callback sit before vc-handle.c's #include "vc-shared.c".
    side = new_side(cache)
    assert index_of(
        side, "static int snp_cpuid_cache_online(unsigned int cpu)"
    ) < index_of(side, "#define sev_printk(fmt, ...)")
    assert not removed(cache)
    # The cached leaves: the three hypervisor-supplied topology leaves and leaf 0xD subleaf 1.
    assert "\t{ 0x1, 0 }, { 0xb, 0 }, { 0x8000001e, 0 }, { 0xd, 1 }," in block
    bodies = _functions(block)
    assert set(bodies) == {
        "snp_cpuid_from_cache",
        "snp_cpuid_xsave_from_cache",
        "snp_cpuid_cache_online",
        "snp_cpuid_cache_init",
    }
    # Written only by the online callback (kernel mode, the unchanged CPUID path).
    for name, body in bodies.items():
        writes = [
            text
            for text in body
            if re.search(r"\bcached->\w+\s*=(?!=)|WRITE_ONCE\(cached", text)
        ]
        assert bool(writes) == (name == "snp_cpuid_cache_online"), name
    online = "\n".join(bodies["snp_cpuid_cache_online"])
    assert (
        "cpuid_count(" in online and "per_cpu_ptr(&snp_cpuid_cache[i], cpu)" in online
    )
    init = "\n".join(bodies["snp_cpuid_cache_init"])
    assert "cc_platform_has(CC_ATTR_GUEST_SEV_SNP)" in init
    assert 'cpuhp_setup_state(CPUHP_AP_ONLINE_DYN, "x86/sev:cpuid-cache",' in init
    assert "arch_initcall(snp_cpuid_cache_init);" in block
    # The readers answer zeros for an entry never filled.
    for name in ("snp_cpuid_from_cache", "snp_cpuid_xsave_from_cache"):
        assert any(
            text.strip() == "leaf->eax = leaf->ebx = leaf->ecx = leaf->edx = 0;"
            for text in bodies[name]
        ), name
    # vc-shared.c: the user branch, and every cache symbol, inside #ifndef __BOOT_COMPRESSED.
    assert not removed(user)
    side = new_side(user)
    start = index_of(side, "#ifndef __BOOT_COMPRESSED")
    end = index_of(side, "#endif")
    for position, text in enumerate(side):
        if "cache" in text:
            assert start < position < end, text
    branch = side[start:end]
    guard = index_of(
        branch, "if (user_mode(regs) && (sev_status & MSR_AMD64_SEV_SNP_ENABLED)) {"
    )
    xsave = index_of(branch, "if (leaf.fn == 0xd && leaf.subfn == 1) {")
    answer = index_of(branch, "snp_cpuid_xsave_from_cache(&leaf);")
    first_call = min(
        index
        for index, text in enumerate(branch)
        if "snp_cpuid(" in text and not text.lstrip().startswith(("*", "/*"))
    )
    # The 0xD:1 branch answers from the cache and returns before and without any snp_cpuid().
    assert guard < xsave < answer < first_call
    assert branch[answer + 1] == "\t\t\tret = 0;"
    assert "ret = snp_cpuid(snp_cpuid_from_cache, NULL, &leaf);" in "\n".join(branch)
    # Kernel mode keeps the unchanged GHCB path.
    assert side[end + 1] == "\tret = snp_cpuid(snp_cpuid_hv_ghcb, &ctx, &leaf);"
    assert "snp_cpuid_postprocess" not in "".join(
        entry["path"] for entry in by_name("0003")
    ) and all(
        entry["path"] != "arch/x86/boot/startup/sev-shared.c"
        for entry in by_name("0003")
    )


def test_k_d_clears_kvmclock_before_any_clock_setup():
    (hunk,) = hunks_of(by_name("0004"), "arch/x86/kernel/kvmclock.c")
    plus = added(hunk)
    text = "\n".join(plus)
    assert "if (cc_platform_has(CC_ATTR_GUEST_MEM_ENCRYPT) &&" in text
    assert "(cpu_feature_enabled(X86_FEATURE_TDX_GUEST) ||" in text
    assert "cc_platform_has(CC_ATTR_GUEST_SNP_SECURE_TSC))) {" in text
    assert plus.index("\t\tkvmclock = 0;") + 1 == plus.index("\t\treturn;")
    for forbidden in (
        "wrmsr",
        "calibrate_tsc",
        "paravirt_set_sched_clock",
        "kvm_register_clock",
    ):
        assert forbidden not in text
    side = new_side(hunk)
    # After the unchanged first test, before the first MSR selection.
    assert (
        index_of(side, "if (!kvm_para_available() || !kvmclock)")
        < index_of(side, "kvmclock = 0;")
        < index_of(side, "if (kvm_para_has_feature(KVM_FEATURE_CLOCKSOURCE2)) {")
    )


def test_k_e_refuses_user_mode_before_the_ghcb_call():
    (hunk,) = hunks_of(by_name("0005"), "arch/x86/coco/sev/vc-shared.c")
    assert not removed(hunk)
    side = new_side(hunk)
    secure = index_of(side, "if (sev_status & MSR_AMD64_SNP_SECURE_TSC)")
    guard = index_of(side, "if (user_mode(ctxt->regs))")
    assert side[guard + 1] == "\t\treturn ES_UNSUPPORTED;"
    assert (
        secure
        < guard
        < index_of(side, "ret = sev_es_ghcb_hv_call(ghcb, ctxt, exit_code, 0, 0);")
    )
    # No #ifdef: the decompressor's copy compiles the test too (asm/ptrace.h).
    assert not any(text.startswith("#") for text in added(hunk))


def test_k_g_guards_every_shared_page_on_memory_encryption():
    hunks = hunks_of(by_name("0006"), "arch/x86/kernel/kvm.c")
    plus = [text for hunk in hunks for text in added(hunk)]
    assert "\tif (cc_platform_has(CC_ATTR_GUEST_MEM_ENCRYPT))" in plus
    assert "\tbool shared_pages = !cc_platform_has(CC_ATTR_GUEST_MEM_ENCRYPT);" in plus
    conditions = [text for text in plus if text.lstrip().startswith("if (")]
    assert conditions and all(
        CC in text or "shared_pages &&" in text for text in conditions
    ), conditions
    for feature in (
        "KVM_FEATURE_STEAL_TIME",
        "KVM_FEATURE_PV_EOI",
        "KVM_FEATURE_ASYNC_PF_INT",
    ):
        assert any(
            feature in text and "shared_pages &&" in text for text in plus
        ), feature
    # Each changed line only adds the guard.
    minus = [text for hunk in hunks for text in removed(hunk)]
    changed = [text for text in plus if "shared_pages &&" in text]
    assert [text.replace("shared_pages && ", "") for text in changed] == minus


def test_k_h_refuses_only_usable_ram_in_the_system_memory_handler():
    hunks = hunks_of(by_name("0007"), "drivers/acpi/acpica/exregion.c")
    check = hunks[1]
    text = "\n".join(added(check))
    assert CC in text
    assert re.findall(r"E820_TYPE_\w+", text) == ["E820_TYPE_RAM"]
    assert "e820__mapped_any(address, (u64)address + map_length," in text
    assert "return_ACPI_STATUS(AE_AML_ILLEGAL_ADDRESS);" in text
    assert "ACPI_FREE(mm);" in text
    side = new_side(check)
    assert index_of(side, "e820__mapped_any(") < index_of(
        side, "/* Create a new mapping starting at the address given */"
    )
    assert not removed(check)


def test_k_i_skips_every_identity_but_kvm_before_detect():
    include, loop = hunks_of(by_name("0008"), "arch/x86/kernel/cpu/hypervisor.c")
    assert [text for text in added(include)] == ["#include <linux/cc_platform.h>"]
    assert not removed(loop)
    side = new_side(loop)
    nopv = index_of(side, "if (unlikely(nopv) && !(*p)->ignore_nopv)")
    skip = index_of(side, "if (cc_platform_has(CC_ATTR_GUEST_MEM_ENCRYPT)) {")
    detect = index_of(side, "pri = (*p)->detect();")
    assert nopv < skip < detect
    plus = "\n".join(added(loop))
    assert plus.count("cc_platform_has(") == 1
    assert "if (*p != &x86_hyper_kvm)" in plus
    assert "#ifdef CONFIG_KVM_GUEST" in plus and "#else" in plus
    for untouched in ("hypervisors[]", "init_platform", "->detect", "x86_hyper_xen"):
        assert untouched not in plus.replace("detect() (its", "")


# The bounded search (both trees, byte-identical files): every cpuid_base_hypervisor( call.
SEARCH_RECORD = (
    "arch/x86/include/asm/cpuid/api.h:194",
    "arch/x86/include/asm/acrn.h:28",
    "arch/x86/include/asm/xen/hypervisor.h:46",
    "arch/x86/kvm/cpuid.c:214",
    "arch/x86/kernel/cpu/bhyve.c:32",
    "arch/x86/kernel/kvm.c:898",
    "arch/x86/kernel/jailhouse.c:52",
)


def test_the_search_record_gates_no_other_caller_so_k_i_touches_hypervisor_c_only():
    readme = (KERNEL / LINE_DIRS[0] / "README.md").read_text()
    for location in SEARCH_RECORD:
        assert f"`{location}`" in readme or location in readme, location
    assert "**none is**" in readme
    # The record gates nothing: K-I's patch is hypervisor.c alone.
    assert [entry["path"] for entry in by_name("0008")] == [
        "arch/x86/kernel/cpu/hypervisor.c"
    ]
    for helper in ("jailhouse_paravirt", "xen_parse_nopv", "xen_hvm_early_write"):
        assert helper in readme, helper


# --- K-J and the board record --------------------------------------------------------------------

KJ = {
    "arch/x86/kernel/hpet.c": "hpet_late_init",
    "arch/x86/kernel/quirks.c": "ich_force_enable_hpet",
    "drivers/pci/quirks.c": "asus_hides_smbus_lpc_ich6_suspend",
}


def _k_j(line_dir: str = LINE_DIRS[0]) -> list[dict]:
    (name,) = [name for name in patches(line_dir) if name.startswith("0009")]
    return patches(line_dir)[name]


def test_k_j_touches_exactly_its_three_functions_and_one_include_each():
    files = _k_j()
    assert [entry["path"] for entry in files] == list(KJ)
    for entry in files:
        include, function = entry["hunks"]
        assert added(include) == ["#include <linux/cc_platform.h>"] and not removed(
            include
        )
        assert re.search(rf"\b{KJ[entry['path']]}\(", function["header"])
        assert not removed(function)
        conditions = [
            text for text in added(function) if text.lstrip().startswith("if (")
        ]
        assert conditions == [f"\tif ({CC})"] or conditions == [
            f"\t\tif ({CC}) {{"
        ], conditions
    plus = "\n".join(
        text for entry in files for hunk in entry["hunks"] for text in added(hunk)
    )
    for untouched in ("hpet_enable", "acpi/boot.c", "EXPORT_SYMBOL"):
        assert untouched not in plus


def test_k_j_a_refuses_a_forced_hpet_inside_the_no_address_branch():
    hpet = hunks_of(_k_j(), "arch/x86/kernel/hpet.c")[1]
    side = new_side(hpet)
    # The hunk's context is the !hpet_address branch's own lines: its unchanged
    # !force_hpet_address test and the adoption of the forced address (v7.0 has both only there).
    unchanged = index_of(side, "if (!force_hpet_address)")
    refusal = index_of(side, f"if ({CC}) {{")
    adopt = index_of(side, "hpet_address = force_hpet_address;")
    assert unchanged < refusal < adopt
    assert side[unchanged + 1] == "\t\t\treturn -ENODEV;"
    plus = added(hpet)
    assert any(text.lstrip().startswith("pr_info(") for text in plus)
    assert "force_hpet_address);" in "\n".join(plus)
    assert plus.count("\t\t\treturn -ENODEV;") == 1


@pytest.mark.parametrize("path", ["arch/x86/kernel/quirks.c", "drivers/pci/quirks.c"])
def test_k_j_b_and_c_return_before_reading_the_rcba(path):
    function = hunks_of(_k_j(), path)[1]
    side = new_side(function)
    first_test = (
        0
        if path == "drivers/pci/quirks.c"
        else index_of(side, "if (hpet_address || force_hpet_address)")
    )
    if path == "drivers/pci/quirks.c":
        first_test = index_of(side, "if (likely(!asus_hides_smbus))")
    guard = index_of(side, f"if ({CC})")
    assert side[guard + 1] == "\t\treturn;"
    assert (
        first_test < guard < index_of(side, "pci_read_config_dword(dev, 0xF0, &rcba);")
    )


def _board_hpet_bindings(board: dict) -> list[str]:
    return [
        device["id"]
        for device in board["devices"]
        if device.get("binding") == "tables+kernel"
    ]


def _hpet_binding_holds(
    board: dict, line_dirs=LINE_DIRS, kernel: Path = KERNEL
) -> None:
    """The HPET is the only ``tables+kernel`` device, and only while both sets carry K-J."""

    assert _board_hpet_bindings(board) == ["B15"]
    (hpet,) = [device for device in board["devices"] if device["id"] == "B15"]
    assert hpet["device"].startswith("HPET")
    for line_dir in line_dirs:
        names = [path.name for path in (kernel / line_dir).glob("0009-k-j-*.patch")]
        assert names, f"{line_dir} carries no K-J"
        text = (kernel / line_dir / names[0]).read_text()
        for path in KJ:
            assert f"+++ b/{path}" in text, (line_dir, path)


def test_the_hpet_binding_needs_k_j_in_both_sets():
    _hpet_binding_holds(json.loads(BOARD.read_bytes()))


def test_the_binding_rule_refuses_a_set_without_k_j(tmp_path):
    # The cross-check itself: K-J removed from one set fails it (a scratch copy).
    for line_dir in LINE_DIRS:
        target = tmp_path / line_dir
        target.mkdir(parents=True)
        for path in (KERNEL / line_dir).iterdir():
            (target / path.name).write_bytes(path.read_bytes())
    (
        tmp_path / LINE_DIRS[1] / "0009-k-j-no-forced-hpet-or-host-chosen-rcba.patch"
    ).unlink()
    with pytest.raises(AssertionError, match="carries no K-J"):
        _hpet_binding_holds(json.loads(BOARD.read_bytes()), kernel=tmp_path)
