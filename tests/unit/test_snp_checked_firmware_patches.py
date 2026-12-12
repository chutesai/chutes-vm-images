"""The four firmware patches (FW-1 to FW-4), checked as source.

Each patch touches only its named edk2 files and functions, every C hunk header names the
``edk2-stable202605`` function it changes, and each patch's closure is present in the text; the
recipe's applier checks the hunk contexts against the edk2 tree at every build. The committed
fw_cfg name list is checked here too.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIRMWARE = ROOT / "firmware"
PATCH_DIR = FIRMWARE / "patches" / "amd-sev-checked"
NAMES = FIRMWARE / "amd-sev-checked-fwcfg-names.json"


def _builder():
    spec = importlib.util.spec_from_file_location(
        "patch_guard_builder", FIRMWARE / "build-reproducible.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BUILDER = _builder()


def sections(name: str) -> dict[str, dict]:
    """Per file: created?, hunk headers, added, removed and context lines (CRLF stripped)."""

    lines = (FIRMWARE / name).read_bytes().split(b"\n")
    result: dict[str, dict] = {}
    current = None
    for raw, following in zip(lines, lines[1:] + [b""]):
        line = raw.decode("utf-8")
        if line.startswith("--- ") and following.startswith(b"+++ "):
            path = following.decode()[6:]
            current = result.setdefault(
                path,
                {
                    "created": line == "--- /dev/null",
                    "hunks": [],
                    "added": [],
                    "removed": [],
                    "context": [],
                },
            )
            continue
        if current is None or line.startswith("+++ "):
            continue
        if line.startswith("@@"):
            current["hunks"].append(line)
        elif line.startswith("+"):
            current["added"].append(line[1:].rstrip("\r"))
        elif line.startswith("-"):
            current["removed"].append(line[1:].rstrip("\r"))
        elif line.startswith(" "):
            current["context"].append(line[1:].rstrip("\r"))
    return result


def test_each_patch_touches_only_its_named_files_and_is_locked():
    for name, files in BUILDER.AMD_SEV_CHECKED_PATCHES:
        assert set(sections(name)) == set(files), name
    for variant in ("cpu", "gpu"):
        lock = json.loads(
            (FIRMWARE / f"reproduction-lock.amdsev-checked-{variant}.json").read_bytes()
        )
        assert lock["patches"] == [
            {
                "path": name,
                "sha256": hashlib.sha256((FIRMWARE / name).read_bytes()).hexdigest(),
            }
            for name, _files in BUILDER.AMD_SEV_CHECKED_PATCHES
        ]
    # The patch directory holds exactly the four patches and the attributes file
    # that keeps git from converting their CRLF bytes.
    assert sorted(path.name for path in PATCH_DIR.iterdir()) == sorted(
        [".gitattributes"]
        + [Path(name).name for name, _files in BUILDER.AMD_SEV_CHECKED_PATCHES]
    )
    assert "*.patch -text -whitespace" in (
        (PATCH_DIR / ".gitattributes").read_text().splitlines()
    )


def test_every_c_hunk_names_its_stable202605_function():
    expected = {
        "OvmfPkg/QemuKernelLoaderFsDxe/QemuKernelLoaderFsDxe.c": [
            "QemuKernelVerifyBlob",
            "QemuKernelRegisterIgvmBlobs",
        ],
        "OvmfPkg/AmdSev/BlobVerifierLibSevHashes/BlobVerifierSevHashes.c": [
            "VerifyBlob",
            "VerifyBlob",
        ],
        "OvmfPkg/Library/PlatformBootManagerLib/BdsPlatform.c": [
            "PlatformBootManagerAfterConsole"
        ],
        "OvmfPkg/IncompatiblePciDeviceSupportDxe/IncompatiblePciDeviceSupport.c": [
            "CheckDevice",
            "CheckDevice",
            "DriverInitialize",
        ],
        "OvmfPkg/Library/AcpiPlatformLib/QemuFwCfgAcpi.c": ["InstallQemuFwCfgTables"],
        "OvmfPkg/AcpiPlatformDxe/AcpiPlatform.c": [
            "InstallAcpiTables",
            "InstallAcpiTables",
        ],
    }
    found = {}
    for name, _files in BUILDER.AMD_SEV_CHECKED_PATCHES:
        for path, section in sections(name).items():
            if path.endswith(".c") and not section["created"]:
                found[path] = [
                    function
                    for header in section["hunks"]
                    for function in re.findall(r"@@ .*? @@ (\w+) \(", header)
                ]
    assert found == expected
    # The include-only hunks (no function context) are the ones adding a header.
    for name, _files in BUILDER.AMD_SEV_CHECKED_PATCHES:
        for path, section in sections(name).items():
            if not path.endswith(".c") or section["created"]:
                continue
            for header in section["hunks"]:
                if not re.search(r"@@ .*? @@ (\w+) \(", header):
                    assert re.fullmatch(r"@@ -\d+,\d+ \+\d+,\d+ @@", header), header


def test_fw1_verifies_every_blob_and_refuses_igvm_and_absent_guids():
    patch = sections(BUILDER.AMD_SEV_CHECKED_PATCHES[0][0])
    loader = patch["OvmfPkg/QemuKernelLoaderFsDxe/QemuKernelLoaderFsDxe.c"]
    assert '  if ((StrCmp (FileName, L"kernel") != 0) &&' in loader["removed"]
    assert "    return EFI_SUCCESS;" in loader["removed"]
    assert not [line for line in loader["added"] if "return" in line]
    assert '    VerifyBlob (L"igvm", NULL, 0, EFI_SUCCESS);' in loader["added"]
    verifier = patch["OvmfPkg/AmdSev/BlobVerifierLibSevHashes/BlobVerifierSevHashes.c"]
    assert verifier["removed"][-1] == "  return EFI_SUCCESS;"
    assert "  CpuDeadLoop ();" in verifier["added"]
    assert "  return EFI_ACCESS_DENIED;" in verifier["added"]


def test_fw2_dead_loops_after_a_returned_direct_boot_in_an_snp_guest():
    patch = sections(BUILDER.AMD_SEV_CHECKED_PATCHES[1][0])
    bds = patch["OvmfPkg/Library/PlatformBootManagerLib/BdsPlatform.c"]
    assert "#include <Library/MemEncryptSevLib.h>" in bds["added"]
    assert "  if (MemEncryptSevSnpIsEnabled ()) {" in bds["added"]
    assert "    CpuDeadLoop ();" in bds["added"]
    assert not bds["removed"]
    text = (FIRMWARE / BUILDER.AMD_SEV_CHECKED_PATCHES[1][0]).read_text()
    # The check sits right after TryRunningQemuKernel ()'s call (hunk context).
    assert text.index("TryRunningQemuKernel ();") < text.index(
        "MemEncryptSevSnpIsEnabled ()"
    )
    inf = patch["OvmfPkg/Library/PlatformBootManagerLib/PlatformBootManagerLib.inf"]
    assert inf["added"] == ["  MemEncryptSevLib"] and not inf["removed"]
    # PcdBootRestrictToFirmware|TRUE is pinned: no patch touches it and the recipe refuses a
    # patched copy that does not set it exactly once, before the build.
    for name, _files in BUILDER.AMD_SEV_CHECKED_PATCHES:
        assert "PcdBootRestrictToFirmware" not in "\n".join(
            line
            for section in sections(name).values()
            for line in section["added"] + section["removed"]
        )
    for variant in ("cpu", "gpu"):
        script = BUILDER.amd_sev_checked_recipe(variant).splitlines()
        pin = script.index(BUILDER.BOOT_RESTRICT_PCD_CHECK)
        assert pin < next(
            index for index, line in enumerate(script) if line.startswith("build -p ")
        )
    assert "PcdBootRestrictToFirmware[|]TRUE" in BUILDER.BOOT_RESTRICT_PCD_CHECK


def test_fw3_skips_option_roms_in_every_confidential_guest():
    patch = sections(BUILDER.AMD_SEV_CHECKED_PATCHES[2][0])
    ipds = patch[
        "OvmfPkg/IncompatiblePciDeviceSupportDxe/IncompatiblePciDeviceSupport.c"
    ]
    assert "  if (PcdGet64 (PcdPciMmio64Size) == 0) {" in ipds["removed"]
    assert "  if ((PcdGet64 (PcdPciMmio64Size) == 0) && !CcProbe ()) {" in ipds["added"]
    assert "  if (PcdGet64 (PcdPciMmio64Size) != 0) {" in ipds["added"]
    # The option-ROM descriptor stays keyed on CcProbe () (unchanged lines).
    assert not [line for line in ipds["removed"] if "mOptionRomConfiguration" in line]
    assert "  if (CcProbe ()) {" in ipds["context"]


def test_fw4_links_the_guard_and_checks_between_the_passes():
    patch = sections(BUILDER.AMD_SEV_CHECKED_PATCHES[3][0])
    dsc = patch["OvmfPkg/AmdSev/AmdSevX64.dsc"]
    assert dsc["removed"] == ["  OvmfPkg/AcpiPlatformDxe/AcpiPlatformDxe.inf"]
    assert dsc["added"][0] == "  OvmfPkg/AcpiPlatformDxe/AcpiPlatformDxe.inf {"
    assert (
        "      TpmMeasurementLib|OvmfPkg/Library/ChutesPlatformTableGuardLib/"
        "ChutesPlatformTableGuardLib.inf"
    ) in dsc["added"]
    for forbidden in ("TPM2_ENABLE", "SECURE_BOOT_ENABLE", "CC_MEASUREMENT_ENABLE"):
        assert not [line for line in dsc["added"] if forbidden in line]
    acpi = patch["OvmfPkg/Library/AcpiPlatformLib/QemuFwCfgAcpi.c"]
    assert "  ChutesPlatformTableGuardCheck ();" in acpi["added"]
    assert not acpi["removed"]
    # No hunk at either TpmMeasureAndLogData site: the module-scoped override feeds the guard.
    assert not [
        line
        for line in acpi["added"] + acpi["removed"] + acpi["context"]
        if "TpmMeasureAndLogData (" in line
    ]
    text = (FIRMWARE / BUILDER.AMD_SEV_CHECKED_PATCHES[3][0]).read_text()
    hunk = text[text.index("@@ -1246,") :]
    hunk = hunk[: hunk.index("\n--- ")]
    # At the exact lines after the first-pass loop's closing braces (the applier enforces the
    # position against the edk2 tree) and before InstalledKey's allocation.
    assert hunk.startswith("@@ -1246,6 +1247,15 @@ InstallQemuFwCfgTables (")
    first_pass_end = hunk.index("\n     }\n   }\n \n")
    check = hunk.index("ChutesPlatformTableGuardCheck ();")
    installed = hunk.index("InstalledKey = AllocatePool")
    assert first_pass_end < check < installed
    platform = patch["OvmfPkg/AcpiPlatformDxe/AcpiPlatform.c"]
    refusals = [
        line
        for line in platform["added"]
        if "ChutesPlatformTableGuardRefuseInstaller" in line
    ]
    assert len(refusals) == 2
    assert any("Cloud-Hypervisor" in line for line in refusals)
    assert any("QEMU fw_cfg" in line for line in refusals)
    assert not platform["removed"]


def test_fw4_guard_reads_the_verified_cmdline_and_keeps_the_contract():
    patch = sections(BUILDER.AMD_SEV_CHECKED_PATCHES[3][0])
    base = "OvmfPkg/Library/ChutesPlatformTableGuardLib/"
    shim = "\n".join(patch[base + "ChutesPlatformTableGuardLib.c"]["added"])
    core = "\n".join(patch[base + "ChutesPlatformTableGuardCore.c"]["added"])
    header = "\n".join(patch[base + "ChutesPlatformTableGuardCore.h"]["added"])
    inf = "\n".join(patch[base + "ChutesPlatformTableGuardLib.inf"]["added"])
    for created in (
        base + "ChutesPlatformTableGuardLib.c",
        base + "ChutesPlatformTableGuardCore.c",
        base + "ChutesPlatformTableGuardCore.h",
        base + "ChutesPlatformTableGuardLib.inf",
        "OvmfPkg/Include/Library/ChutesPlatformTableGuardLib.h",
    ):
        assert patch[created]["created"], created
    # The command line comes from the QEMU kernel loader file system, never fw_cfg.
    assert 'L"cmdline"' in shim and "LocateDevicePath" in shim
    assert "QEMU_KERNEL_LOADER_FS_MEDIA_GUID" in shim
    for fwcfg in ("QemuFwCfgSelectItem", "QemuFwCfgFindFile", "QemuFwCfgRead"):
        assert fwcfg not in shim + core
    # The SEV-SNP probe, the BaseCryptLib SHA-384 and the refusal idiom.
    assert (
        "CcProbe () == CcGuestTypeAmdSev" in shim
        and "MemEncryptSevSnpIsEnabled ()" in shim
    )
    assert "Sha384Init" in shim and "Sha384Final" in shim
    assert "SerialPortWrite" in shim and "CpuDeadLoop ()" in shim
    assert "LIBRARY_CLASS                  = TpmMeasurementLib|DXE_DRIVER" in inf
    # The transcript and token constants: the tag, the key literal, the hex length, the member bound.
    assert '#define CHUTES_PTG_ENFORCEMENT  "ovmf-fwcfg-transcript-v1"' in header
    assert '#define CHUTES_PTG_TOKEN_KEY    "chutes.platform_tables="' in header
    assert "#define CHUTES_PTG_HEX_SIZE     96" in header
    assert "#define CHUTES_PTG_MAX_MEMBERS  16" in header
    assert "#define CHUTES_PTG_DIGEST_SIZE  48" in header
    assert '"0123456789abcdef"' in core


@pytest.mark.parametrize(
    "name", [name for name, _files in BUILDER.AMD_SEV_CHECKED_PATCHES]
)
def test_every_patch_is_ascii_crlf_edk2_text(name):
    raw = (FIRMWARE / name).read_bytes()
    raw.decode("ascii")
    body = raw[raw.index(b"\n--- ") + 1 :]
    # Every hunk line carries edk2's CRLF; the diff headers and hunk headers are plain LF.
    for line in body.split(b"\n")[:-1]:
        if line.startswith((b"--- ", b"+++ ", b"@@ ")):
            assert not line.endswith(b"\r"), line
        else:
            assert line.endswith(b"\r"), line
    # No patch hunk enables a TPM or Secure Boot stack anywhere.
    text = body.decode("ascii")
    assert "TPM2_ENABLE" not in text
    assert "SECURE_BOOT_ENABLE" not in text


# --- the committed fw_cfg name list ---------------------------------------------------------------

# Every fw_cfg item an AmdSev build can read, by kind (selectors and names); the scan's findings
# add no other name.
CONSUMED_NAMES = {
    "etc/table-loader",
    "etc/acpi/rsdp",
    "etc/acpi/tables",
    "etc/boot/",
    "opt/ovmf/X-PciMmio64Mb",
    "etc/hardware-info",
    "etc/reserved-memory-end",
    "etc/extra-pci-roots",
    "bootorder",
    "BootMenu",
    "etc/boot-menu-wait",
    "opt/org.tianocore/EFIShellSupport",
    "opt/org.tianocore/FirmwareSetupSupport",
    "etc/system-states",
    "opt/org.tianocore/PagingLevel",
    "opt/org.tianocore/X-Cpuhp-Bugcheck-Override",
    "opt/ovmf/PcdSetNxForStack",
    "etc/msr_feature_control",
    "etc/fdt",
    "etc/e820",
    "etc/smbios/smbios-tables",
    "etc/smbios/smbios-anchor",
    "etc/ramfb",
    "etc/tpm/log",
    "etc/tpm/config",
    "etc/smi/supported-features",
    "etc/smi/requested-features",
    "etc/smi/features-ok",
    "opt/org.tianocore/EnableLegacyLoader",
    "opt/ovmf/MemDebugLogPages",
}
CONSUMED_SELECTORS = {
    "QemuFwCfgItemSmpCpuCount",
    "QemuFwCfgItemSignature",
    "QemuFwCfgItemInterfaceVersion",
    "QemuFwCfgItemFileDir",
    "QemuFwCfgItemBootMenu",
    "QemuFwCfgItemKernelSize",
    "QemuFwCfgItemKernelData",
    "QemuFwCfgItemKernelSetupSize",
    "QemuFwCfgItemKernelSetupData",
    "QemuFwCfgItemInitrdSize",
    "QemuFwCfgItemInitrdData",
    "QemuFwCfgItemCommandLineSize",
    "QemuFwCfgItemCommandLineData",
}
BUILD_FLAG_ITEMS = {
    "opt/org.tianocode/sp800155evt/%d": "handling",
    "opt/org.tianocore/SDCardSupport": "removed_at_build",
}
KINDS = ("handling", "not_linked", "removed_at_build")


def test_the_committed_name_list_carries_every_group_with_its_handling():
    raw = NAMES.read_bytes()
    document = json.loads(raw)
    assert raw.decode("ascii") == json.dumps(document, indent=1, sort_keys=True) + "\n"
    assert set(document) == {
        "schema",
        "version",
        "rule",
        "edk2_commit",
        "dsc",
        "names",
        "selectors",
    }
    assert document["schema"] == "chutes.amd-sev-checked-fwcfg-names.v1"
    assert document["version"] == 1
    assert document["edk2_commit"] == "b03a21a63e3bd001f52c527e5a57feddb53a690b"
    assert document["dsc"] == "OvmfPkg/AmdSev/AmdSevX64.dsc"
    names = {entry["name"]: entry for entry in document["names"]}
    assert [entry["name"] for entry in document["names"]] == sorted(names)
    assert set(names) == CONSUMED_NAMES | set(BUILD_FLAG_ITEMS)
    for name, entry in names.items():
        kinds = [kind for kind in KINDS if kind in entry]
        assert len(kinds) == 1 and entry[kinds[0]], name
        assert set(entry) <= {"name", "group", "limit", *KINDS}, name
        assert entry["group"], name
    # Only the two over-approximated library readers are recorded as not linked.
    assert {name for name, entry in names.items() if "not_linked" in entry} == {
        "etc/tpm/config",
        "opt/ovmf/MemDebugLogPages",
    }
    selectors = {entry["name"]: entry for entry in document["selectors"]}
    assert [entry["name"] for entry in document["selectors"]] == sorted(selectors)
    assert set(selectors) == CONSUMED_SELECTORS
    for name, entry in selectors.items():
        assert (
            set(entry) == {"name", "group", "handling"} and entry["handling"]
        ), name


def test_the_build_flag_items_are_recorded():
    names = {entry["name"]: entry for entry in json.loads(NAMES.read_bytes())["names"]}
    for name, kind in BUILD_FLAG_ITEMS.items():
        assert kind in names[name], name
        assert "(added with the locked build flags)" in names[name]["group"], name
    evt = names["opt/org.tianocode/sp800155evt/%d"]
    assert evt["handling"].startswith("harmless in the AmdSev build")
    assert "TPM2_ENABLE" in evt["handling"] and "Tcg2Dxe" in evt["handling"]
    assert "TPM2_ENABLE" in evt["limit"] and "checked before use" in evt["limit"]
    sd = names["opt/org.tianocore/SDCardSupport"]
    assert "-D SDCARD_ENABLE=FALSE" in sd["removed_at_build"]
    assert "SdMmcPciHcDxe" in sd["removed_at_build"]
    assert " ".join(BUILDER.CHECKED_BUILD_FLAGS) in sd["removed_at_build"]
