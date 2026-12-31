"""The SEV-SNP platform-table predictor's driver and the platform-table document's guard.

``guest-tools/scripts/snp-platform-tables.py`` dumps each SEV-SNP measurement shape (here through a
stub dump tool), folds the transcript and renders the token within the 2033-byte line budget; the
document is declared only from two equal records of distinct registered keys.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import zlib
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "guest-tools/scripts/snp-platform-tables.py"
ACPI_RS = ROOT / "guest-tools/tdx-measure/src/acpi.rs"
VECTORS = ROOT / "tests/fixtures/snp_platform_transcript_vectors_v1.json"
COMMITTED = ROOT / "guest-tools/snp-platform-tables.26.04.json"
IMAGE = "registry.example/qemu-acpi-dump-snp@sha256:" + "a" * 64
# The declared SEV-SNP dump image and the chutes-tdx-measure commit whose Dockerfile builds it
# (Dockerfile.qemu-acpi-dump-snp, its .args, pci-bar-stub.c and build-snp-dump-image.sh). bdc59f6
# changes none of them (nor anything under platform-predictor/) from 7abf397, which built the
# declared digest.
DECLARED_DUMP_IMAGE = (
    "chutes-tdx-measure/qemu-acpi-dump-snp@sha256:"
    "456faa0ea3c7a0767e43cdc0002f25cbe8ab30808b6ba614dbadc19b1e2f2f31"
)
DUMP_IMAGE_SOURCE_COMMIT = "bdc59f6e94c17fcc55bb8fa010281c7eade4df09"


def _driver():
    spec = importlib.util.spec_from_file_location("snp_platform_tables", DRIVER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["snp_platform_tables"] = module
    spec.loader.exec_module(module)
    return module


driver = _driver()

import chutes.guest.__main__ as guest_main  # noqa: E402
from chutes.guest import snp_profiles  # noqa: E402
from chutes.guest.gpu_launch import PLATFORM_SNP_QEMU_PREDICTOR_CPU  # noqa: E402
from chutes.guest.gpu_tdx_profiles import (  # noqa: E402
    SNP_PLATFORM_PROFILE_PATH,
    canonical_profile_bytes,
    load_gpu_platform_profile_contract,
)


@pytest.fixture(scope="module")
def contract():
    return snp_profiles.load()


# --- the transcript, the token and the line budget ----------------------------------------------


def _vector_items(item_set: dict) -> list[bytes]:
    return [
        zlib.decompress(base64.b64decode(item["zlib_base64"]))
        for item in item_set["items"]
    ]


def test_the_fold_reproduces_the_transcript_vectors():
    vectors = json.loads(VECTORS.read_bytes())
    assert vectors["enforcement"] == driver.ENFORCEMENT
    assert vectors["token_key"] == driver.TOKEN_KEY
    checked = 0
    for item_set in vectors["item_sets"]:
        items = _vector_items(item_set)
        assert driver.fold(items) == item_set["transcript"], item_set["id"]
        if not items[0]:
            with pytest.raises(driver.PlatformTablesError, match="empty"):
                driver.transcript_items({driver.LOADER_FILE: items[0]})
            continue
        # The driver's own read order over a dump (blobs by fw_cfg name) gives the items.
        names = driver.loader_allocations(items[0])
        blobs = {driver.LOADER_FILE: items[0], **dict(zip(names, items[1:]))}
        assert driver.transcript_items(blobs) == items, item_set["id"]
        checked += 1
    assert checked == 9


def test_a_loader_allocating_an_unserved_blob_refuses():
    vectors = json.loads(VECTORS.read_bytes())
    added = next(
        item_set
        for item_set in vectors["item_sets"]
        if item_set["id"] == "tampered-added-allocate"
    )
    items = _vector_items(added)
    names = driver.loader_allocations(items[0])
    assert "etc/vmgenid_guid" in names
    blobs = {
        driver.LOADER_FILE: items[0],
        "etc/acpi/tables": b"t",
        "etc/acpi/rsdp": b"r",
    }
    with pytest.raises(driver.PlatformTablesError, match="does not serve"):
        driver.transcript_items(blobs)
    with pytest.raises(driver.PlatformTablesError, match="whole number"):
        driver.loader_allocations(b"x" * 100)


def test_render_token_and_the_line_budget():
    members = [hashlib.sha384(bytes([index])).hexdigest() for index in range(17)]
    assert driver.render_token([members[1], members[0], members[1]]) == (
        driver.TOKEN_KEY + ",".join(sorted(members[:2]))
    )
    for bad in ([], members, [members[0].upper()], [members[0][:-1]]):
        with pytest.raises(driver.PlatformTablesError):
            driver.render_token(bad)
    # The budget at its boundary: 2033 bytes accepted, 2034 refused.
    assert driver.check_line_budget("x" * 2033) == "x" * 2033
    with pytest.raises(driver.PlatformTablesError, match="2034 bytes exceeds"):
        driver.check_line_budget("x" * 2034)
    # The worst case each section can reach (16 members, the console token) fits.
    sixteen = driver.render_token(members[:16])
    for section in ("chute", "storage", "gpu"):
        line = driver.worst_case_line(section, sixteen)
        assert driver.check_line_budget(line) == line
        assert len(line) < driver.LINE_BUDGET
    assert driver.WORST_CASE_BASE_LINES["gpu"].endswith(
        " ro management_mode=platform efi=noruntime"
    )


def test_the_hardening_tokens_and_the_predictor_cpu_are_the_shared_values(contract):
    from chutes_agent.gpu_boot_gate import CMDLINE_HARDENING_TOKENS

    assert driver.HARDENING_TOKENS == CMDLINE_HARDENING_TOKENS
    assert PLATFORM_SNP_QEMU_PREDICTOR_CPU == contract.predictor_cpu
    assert driver.FIRMWARE == {"cpu": "OVMF.amdsev.fd", "gpu": "OVMF.amdsev.1g.fd"}
    assert contract.firmware_filename("chute") == driver.FIRMWARE["cpu"]


# --- the measurement shapes against the live argv ---------------------------------------------


def _live_argv(role: str, profile) -> list[str]:
    args = Namespace(
        image=f"/run/chutes/{role}.qcow2",
        pass_gpus=False,
        foreground=False,
        config_volume="/run/chutes/config.qcow2",
        cache_volume="/run/chutes/chutefs-data.raw" if role == "storage" else None,
        storage_volume="/run/chutes/scratch.raw",
        ssh_port=10022,
        ssh=False,
        network_type="tap",
        net_iface="vmtap7",
        net_queues=4,
        instance_id=f"{role}-host",
        mem=profile.memory_arg,
        vcpus=profile.vcpus,
        guest_cid=44,
        mac=driver.PREDICTOR_MAC,
        tee_type="sev-snp",
        tdx_profile=None,
        snp_profile=profile.profile_id,
        snp_cpu_type=None,
        snp_policy="0x30000",
        host_data=None,
        id_block=None,
        id_auth=None,
        kernel=f"/run/chutes/{role}.vmlinuz",
        initrd=f"/run/chutes/{role}.initrd",
        append="root=/dev/mapper/verity-root ro",
        readonly_root=True,
        machine_type=None,
        gpu_assignment=None,
        gpu_profile=None,
        gpu_shape=None,
        gpu_guest_pci_slot=[],
        launch_role=role,
    )
    run = MagicMock(return_value=MagicMock(returncode=0))
    with (
        patch.object(guest_main, "require_qemu_sandbox_support"),
        patch.object(guest_main.subprocess, "run", run),
        patch.object(guest_main, "print_vm_status"),
        patch.object(guest_main, "use_numa_topology", return_value=False),
        patch.object(guest_main, "detect_gpu_numa_nodes", return_value=[]),
        # Nothing starts here, so there is no TAP, user or process to look at.
        patch.object(guest_main, "require_free_tap"),
        patch.object(guest_main, "require_unused_user"),
        patch.object(guest_main, "_started_wrongly", return_value=None),
    ):
        assert guest_main.launch_vm(args) == 0
    argv = run.call_args.args[0]
    # From QEMU's own command on: what is put before it belongs to the start.
    return argv[argv.index("numactl") + 2 :]


def _values(argv: list[str], flag: str) -> list[str]:
    return [value for key, value in zip(argv, argv[1:]) if key == flag]


def _drive_ids(argv: list[str]) -> list[str]:
    return [
        re.search(r"(?:^|,)id=([^,]+)", drive).group(1)
        for drive in _values(argv, "-drive")
    ]


@pytest.mark.parametrize("role", ["chute", "storage"])
def test_every_dump_argv_is_the_live_argv_with_only_the_predictor_substitutions(
    contract, role
):
    for profile in contract.profiles:
        live = _live_argv(role, profile)
        shape = driver.measurement_shape(contract, role, profile)
        dump = driver.dump_argv(shape)
        # Unchanged: the size, the board's -global lines, every device in order.
        for flag in ("-m", "-smp", "-global", "-device"):
            assert _values(dump, flag) == _values(live, flag), (profile, flag)
        assert _drive_ids(dump) == _drive_ids(live)
        # The predictor substitutions, and nothing else.
        (machine,) = _values(live, "-machine")
        assert _values(dump, "-machine") == [
            machine.replace(",confidential-guest-support=sev0", ",smm=off")
        ]
        assert _values(live, "-cpu") == [contract.cpu]
        assert _values(dump, "-cpu") == [contract.predictor_cpu]
        assert (_values(live, "-accel"), _values(dump, "-accel")) == (["kvm"], ["tcg"])
        assert _values(dump, "-object") == [
            f"memory-backend-file,id=ram0,size={profile.memory_arg},"
            "mem-path=/output/guest-memory,reserve=off,discard-data=on"
        ]
        assert not any("sev-snp-guest" in value for value in dump)
        assert any("sev-snp-guest" in value for value in _values(live, "-object"))
        assert _values(dump, "-serial") == ["null"]
        assert _values(dump, "-netdev") == ["hubport,id=n0,hubid=0"]
        assert _values(dump, "-bios") == [driver.DUMP_FIRMWARE_IN_CONTAINER]
        # No named fw_cfg boot blob reaches the dump.
        for flag in ("-kernel", "-initrd", "-append", "-fw_cfg", "-smbios"):
            assert flag not in dump
        # romfile= on every ROM-capable device (the NIC).
        nics = [
            value for value in _values(dump, "-device") if "virtio-net-pci" in value
        ]
        assert nics and all(value.endswith(",romfile=") for value in nics)
        devices = 5 if role == "storage" else 4
        assert len(_values(dump, "-device")) == devices


def test_the_dump_argv_follows_acpi_rs_build_qemu_args():
    """Source guard: ``dump_argv`` mirrors tdx-measure's ``build_qemu_args`` order."""

    source = ACPI_RS.read_text()
    start = source.index("fn build_qemu_args(")
    body = source[start : source.index("        None => {", start)]
    order = re.findall(
        r'push\(&mut args, "(-[a-z_]+)"|args\.push\("(-[a-z-]+)"\.into\(\)\)', body
    )
    flags = [first or second for first, second in order]
    assert flags == [
        "-accel",
        "-m",
        "-smp",
        "-cpu",
        "-no-reboot",
        "-nodefaults",
        "-vga",
        "-nographic",
        "-bios",
        "-machine",
        "-global",
        "-object",
        "-numa",
        "-drive",
        "-netdev",
        "-device",
        "-fw_cfg",
        "-smbios",
        "-serial",
    ]
    shape = {
        "accel": "tcg",
        "memory": "8192M",
        "smp": "1",
        "cpu": "c",
        "machine": "m",
        "globals": ["g"],
        "objects": ["o"],
        "numa": ["n"],
        "drives": ["d"],
        "netdevs": ["nd"],
        "devices": ["dev"],
        "fw_cfg": ["f"],
        "smbios": ["s"],
        "serial": "null",
    }
    dump = driver.dump_argv(shape)
    assert [item for item in dump if item.startswith("-")] == flags


def test_the_dump_devices_mirror_acpi_rs_presets():
    """``dump_device`` stands each preset for the pci-bar-stub of ``acpi.rs``'s preset table."""

    source = ACPI_RS.read_text()
    code = source[: source.index("#[cfg(test)]")]
    rows = re.findall(r'\("(x-[a-z0-9-]+)", "([^"]+)", "([^"]+)"\),', code)
    assert (
        dict((mode, (bar0, bar4)) for mode, bar0, bar4 in rows)
        == driver.PRESET_GPU_BARS
    )
    assert (
        f'const PRESET_NVSWITCH_MODE: &str = "{driver.PRESET_NVSWITCH_MODE}";' in code
    )
    assert (
        f'const PRESET_NVSWITCH_BARS: &str = "{driver.PRESET_NVSWITCH_BARS}";' in code
    )
    assert f'const PRESET_IDENTITY: &str = "{driver.PRESET_IDENTITY}";' in code
    # acpi.rs's own preset vectors (presets_are_fixed_bar_stub_layouts).
    tests = source[source.index("fn presets_are_fixed_bar_stub_layouts()") :]
    pairs = re.findall(
        r'\(\s*"(pci-testdev,[^"]+)",\s*"(pci-bar-stub,[^"]+)",\s*\)', tests, re.S
    )
    assert len(pairs) == 3
    for preset, stub in pairs:
        assert driver.dump_device(preset) == re.sub(r"\\\n\s*", "", stub)
    for other in (
        "virtio-net-pci,netdev=n0,romfile=",
        "pci-bar-stub,bus=rp1,addr=0x0,bars=0:1M:m32",
    ):
        assert driver.dump_device(other) == other


def _active_document() -> dict:
    from tests.host.test_gpu_snp_platform_launch import _vector_document

    return _vector_document()


def _write_document(path: Path, document: dict) -> Path:
    path.write_bytes(canonical_profile_bytes(document))
    return path


def test_gpu_shapes_use_the_snp_measurement_sections_with_the_surrogate(
    tmp_path, contract
):
    document_path = _write_document(tmp_path / "snp.json", _active_document())
    document, shapes = driver.active_gpu_shapes(document_path)
    assert document.tee_type == "sev-snp" and len(shapes) == 8
    for profile, shape in shapes:
        sections = driver.gpu_measurement_shape(profile, shape, contract.machine_type)
        assert sections["cpu"] == contract.predictor_cpu
        assert sections["accel"] == "tcg" and "tee_object" not in sections
        assert sections["machine"].endswith(",memory-backend=ram0,smm=off")
        surrogates = [
            device for device in sections["acpi_devices"] if device.startswith("pci-")
        ]
        assert len(surrogates) == shape.gpu_count
        assert all("x-rtxpro6000se=on" in device for device in surrogates)
        dump = driver.dump_argv(sections)
        # The dump runs each preset as the pci-bar-stub it stands for (acpi.rs).
        assert _values(dump, "-device") == [
            driver.dump_device(device) for device in sections["acpi_devices"]
        ]
        stubs = [d for d in _values(dump, "-device") if d.startswith("pci-bar-stub,")]
        assert len(stubs) == shape.gpu_count
        assert all(
            ",bars=0:64M:p64;2:" in d
            and d.endswith(";4:32M:p64," + driver.PRESET_IDENTITY)
            for d in stubs
        )
        assert not any(
            value.startswith(("vfio-pci", "pci-testdev"))
            for value in _values(dump, "-device")
        )
    # The committed SEV-SNP GPU document is inactive with no shapes: nothing to predict.
    committed, none = driver.active_gpu_shapes(SNP_PLATFORM_PROFILE_PATH)
    assert committed.profiles and none == []


# --- the driver end to end with a stub dump tool ----------------------------------------------

STUB = """#!{python}
import json, pathlib, re, sys
sys.path.insert(0, {fixtures!r})
import regenerate_snp_platform_transcript_vectors as vectors

metadata = pathlib.Path(sys.argv[1])
options = dict(zip(sys.argv[2::2], sys.argv[3::2]))
assert set(options) == {{"--snp-dump", "--snp-dump-image", "--snp-qemu-version"}}, options
assert re.fullmatch(r"[^@\\s]+@sha256:[0-9a-f]{{64}}", options["--snp-dump-image"])
assert options["--snp-qemu-version"] == {version!r}
boot = json.loads(metadata.read_text())["boot_config"]
qemu = boot["qemu"]
assert qemu["accel"] == "tcg"
devices = qemu.get("acpi_devices") or qemu["devices"]
with open({log!r}, "a") as log:
    log.write(json.dumps({{"cpus": boot["cpus"], "bios": boot["bios"],
                          "devices": len(devices), "image": options["--snp-dump-image"]}}) + "\\n")
blob = bytearray(vectors._fixture("canonical-defaults"))
dsdt = next(offset for name, offset, _ in vectors.tables_layout(bytes(blob)) if name == "DSDT")
blob[dsdt + 40] ^= boot["cpus"] & 0xFF
blob[dsdt + 41] ^= len(devices) & 0xFF
blob = bytes(blob)
out = pathlib.Path(options["--snp-dump"])
out.mkdir(parents=True, exist_ok=True)
(out / "acpi-tables.bin").write_bytes(blob)
(out / "table-loader.bin").write_bytes(vectors.synthetic_loader(blob))
(out / "rsdp.bin").write_bytes(vectors.synthetic_rsdp(vectors._rsdt_offset(blob)))
"""


@pytest.fixture
def stub(tmp_path, contract):
    log = tmp_path / "dumps.log"
    tool = tmp_path / "stub-tdx-measure"
    tool.write_text(
        STUB.format(
            python=sys.executable,
            fixtures=str(ROOT / "tests/fixtures"),
            version=driver.DUMP_SOURCE_PACKAGES.get(
                contract.qemu_package_version, contract.qemu_package_version
            ),
            log=str(log),
        )
    )
    tool.chmod(0o755)
    return tool, log


@pytest.fixture
def tree(tmp_path):
    """A tree whose two firmware pins are declared (synthetic checking-firmware bytes)."""

    root = tmp_path / "tree"
    (root / "firmware").mkdir(parents=True)
    for variant, payload in (("cpu", b"checked cpu firmware"), ("gpu", b"checked gpu")):
        name = driver.FIRMWARE[variant]
        (root / "firmware" / name).write_bytes(payload)
        (root / "firmware" / f"{name}.sha256").write_text(
            hashlib.sha256(payload).hexdigest() + "\n"
        )
    return root


def _dumps(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_predict_writes_every_role_and_profile(tmp_path, stub, tree, contract):
    tool, log = stub
    body = driver.predict(
        root=tree,
        tool=tool,
        image=IMAGE,
        work=tmp_path / "work",
        gpu_document=SNP_PLATFORM_PROFILE_PATH,
    )
    assert body["status"] == "not-declared" and body["records"] == []
    assert "gpu" not in body  # the committed SEV-SNP GPU document has no active shape
    assert body["firmware"] == {
        variant: driver.read_pin(tree, variant) for variant in ("cpu", "gpu")
    }
    assert body["qemu"] == {
        "package_version": contract.qemu_package_version,
        "binary_sha256": contract.qemu_binary_sha256,
    }
    assert body["contract_sha256"] == contract.sha256
    for role in ("chute", "storage"):
        transcripts = body["roles"][role]["transcripts"]
        assert [item["id"] for item in transcripts] == [
            profile.profile_id for profile in contract.profiles
        ]
        # The stub's T moves with the vCPU count only: four members per role.
        assert len({item["sha384"] for item in transcripts}) == 4
        assert body["roles"][role]["token"] == driver.render_token(
            [item["sha384"] for item in transcripts]
        )
    assert body["roles"]["chute"]["token"] != body["roles"]["storage"]["token"]
    dumps = _dumps(log)
    assert len(dumps) == 32
    assert {Path(item["bios"]).name for item in dumps} == {"OVMF.amdsev.fd"}
    assert {item["image"] for item in dumps} == {IMAGE}


def test_an_active_gpu_document_gets_its_section(tmp_path, stub, tree, contract):
    tool, log = stub
    document_path = _write_document(tmp_path / "snp.json", _active_document())
    body = driver.predict(
        root=tree,
        tool=tool,
        image=IMAGE,
        work=tmp_path / "work",
        gpu_document=document_path,
    )
    load_gpu_platform_profile_contract.cache_clear()
    document = load_gpu_platform_profile_contract(document_path)
    load_gpu_platform_profile_contract.cache_clear()
    gpu = body["gpu"]
    assert gpu["document_sha256"] == document.digest_sha256
    assert [item["id"] for item in gpu["shapes"]] == [
        shape.shape_id for shape in document.profiles[0].shapes
    ]
    assert gpu["token"] == driver.render_token(
        [item["sha384"] for item in gpu["shapes"]]
    )
    gpu_dumps = [
        item for item in _dumps(log) if Path(item["bios"]).name != "OVMF.amdsev.fd"
    ]
    assert len(gpu_dumps) == 8
    assert {Path(item["bios"]).name for item in gpu_dumps} == {"OVMF.amdsev.1g.fd"}
    # The record's inputs cover the document's digest.
    inputs = driver.inputs_document(body, dump_image=IMAGE)
    assert inputs["gpu_document_sha256"] == document.digest_sha256
    other = dict(body, gpu=dict(gpu, document_sha256="0" * 64))
    assert (
        driver.unsigned_record(other, dump_image=IMAGE)["inputs_sha256"]
        != driver.unsigned_record(body, dump_image=IMAGE)["inputs_sha256"]
    )


def test_the_driver_takes_the_dump_image_only_as_a_declared_digest(
    tmp_path, stub, tree
):
    tool, log = stub
    for image in (
        "registry.example/qemu-acpi-dump-snp:latest",
        "qemu-acpi-dump-snp",
        "@sha256:" + "a" * 64,
        IMAGE.upper(),
    ):
        with pytest.raises(driver.PlatformTablesError, match="declared digest"):
            driver.predict(
                root=tree,
                tool=tool,
                image=image,
                work=tmp_path / "work",
                gpu_document=SNP_PLATFORM_PROFILE_PATH,
            )
    assert not log.exists()  # refused before any dump
    # It never builds (or even names) an image builder: the dump tool runs the image.
    source = DRIVER.read_text()
    assert "docker" not in source and "podman" not in source


def test_predict_refuses_an_undeclared_or_mismatched_firmware(tmp_path, stub, tree):
    tool, log = stub
    # The committed tree: both pins are declared and both checked firmwares are committed, each
    # equal to its pin.
    for variant in ("cpu", "gpu"):
        path = driver.require_firmware(ROOT, variant)
        assert path == ROOT / "firmware" / driver.FIRMWARE[variant]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == driver.read_pin(
            ROOT, variant
        )
    # A tree whose CPU pin is not-declared.
    pin = tree / "firmware/OVMF.amdsev.fd.sha256"
    declared = pin.read_text()
    pin.write_text("not-declared\n")
    with pytest.raises(driver.PlatformTablesError, match="not-declared"):
        driver.predict(
            root=tree,
            tool=tool,
            image=IMAGE,
            work=tmp_path / "work",
            gpu_document=SNP_PLATFORM_PROFILE_PATH,
        )
    pin.write_text(declared)
    (tree / "firmware/OVMF.amdsev.fd").write_bytes(b"another firmware")
    with pytest.raises(
        driver.PlatformTablesError, match="does not match its declared pin"
    ):
        driver.predict(
            root=tree,
            tool=tool,
            image=IMAGE,
            work=tmp_path / "work",
            gpu_document=SNP_PLATFORM_PROFILE_PATH,
        )
    assert not log.exists()


# --- the platform-table document's guard --------------------------------------------------------


def test_the_committed_platform_table_document_is_declared_and_bound_to_the_tree(
    contract,
):
    # The document is declared from two equal records of two distinct builder keys over the two
    # declared firmware pins; no gpu section (the committed SEV-SNP GPU document has no active
    # shape). Without a registry the guard checks the records' grammar, equality, distinct keys
    # and body.
    document = json.loads(COMMITTED.read_text())
    assert driver.check(document) == "declared"
    assert document["firmware"] == {
        "cpu": (ROOT / "firmware/OVMF.amdsev.fd.sha256").read_text().strip(),
        "gpu": (ROOT / "firmware/OVMF.amdsev.1g.fd.sha256").read_text().strip(),
    }
    assert document["firmware"] == {
        "cpu": "5ad8f261368a1f85110e2ce67d56b2a03962963c7c10d23dcabc8cd05a7aca55",
        "gpu": "9788c5933fdc7d9881ab13f66d7ee8aa1a1f0773ea1003553fd62971e6cfbc60",
    }
    assert document["contract_sha256"] == contract.sha256
    assert COMMITTED.read_text() == json.dumps(document, indent=2) + "\n"
    assert "gpu" not in document
    profiles = [profile.profile_id for profile in contract.profiles]
    for role in ("chute", "storage"):
        transcripts = document["roles"][role]["transcripts"]
        assert [item["id"] for item in transcripts] == profiles
        assert document["roles"][role]["token"] == driver.render_token(
            [item["sha384"] for item in transcripts]
        )
    records = document["records"]
    assert len(records) == 2
    assert len({item["builder_public_key_sha256"] for item in records}) == 2
    assert {item["output_sha256"] for item in records} == {driver.body_sha256(document)}
    for change, message in (
        (lambda d: d["firmware"].update(gpu="0" * 64), "firmware pins"),
        (lambda d: d["qemu"].update(binary_sha256="0" * 64), "launch contract's"),
        (lambda d: d.update(contract_sha256="0" * 64), "contract's bytes"),
        (lambda d: d["roles"]["chute"].update(token="x"), "does not render its set"),
        (lambda d: d.update(gpu={}), "exactly when the tree's SEV-SNP GPU document"),
        (lambda d: d.update(extra=1), "must contain exactly"),
        (lambda d: d.update(status="declared?"), "status"),
        (lambda d: d.update(records=d["records"][:1]), "exactly two build records"),
    ):
        mutated = copy.deepcopy(document)
        change(mutated)
        with pytest.raises(driver.PlatformTablesError, match=message):
            driver.check(mutated)
    # The undeclared form: no transcript, no token, no records.
    undeclared = copy.deepcopy(document)
    undeclared.update(
        status="not-declared",
        roles={
            role: {"transcripts": [], "token": "not-declared"}
            for role in ("chute", "storage")
        },
        records=[],
    )
    assert driver.check(undeclared) == "not-declared"
    for change, message in (
        (lambda d: d["roles"]["chute"].update(token="x"), "no transcript"),
        (lambda d: d.update(gpu={}), "no gpu section"),
        (lambda d: d.update(records=list(document["records"])), "no records"),
    ):
        mutated = copy.deepcopy(undeclared)
        change(mutated)
        with pytest.raises(driver.PlatformTablesError, match=message):
            driver.check(mutated)


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    from builder_keys_testkit import CosignKey

    directory = tmp_path_factory.mktemp("platform-tables-builder-keys")
    return {name: CosignKey(directory, name) for name in ("alpha", "beta", "gamma")}


@pytest.fixture
def registry(keys, tmp_path, monkeypatch):
    from builder_keys_testkit import cosign_environment, write_registry

    monkeypatch.setenv("PATH", cosign_environment()["PATH"])
    monkeypatch.setenv("COSIGN_PASSWORD", "")
    path = write_registry(
        tmp_path / "builders.json", [("alpha", keys["alpha"]), ("beta", keys["beta"])]
    )
    return driver.records.load_builder_keys(path)


def _signed(key, body: dict, scratch: Path, *, image: str = IMAGE, **overrides) -> dict:
    record = dict(
        driver.unsigned_record(body, dump_image=image),
        builder_public_key_sha256=key.spki_sha256,
    )
    record.update(overrides)
    return dict(record, signature=key.sign_record(record, scratch))


def test_the_committed_platform_table_records_name_the_declared_dump_image():
    # The records cover the dump image: the SEV-SNP dump image that chutes-tdx-measure, at the
    # commit this tree pins, builds reproducibly with build-snp-dump-image.sh (two builds give the
    # same digest). A record over another image does not cover this tree's Dockerfile.
    document = json.loads(COMMITTED.read_text())
    inputs = driver.unsigned_record(document, dump_image=DECLARED_DUMP_IMAGE)[
        "inputs_sha256"
    ]
    assert [item["inputs_sha256"] for item in document["records"]] == [inputs] * 2
    assert _tdx_measure_commit() == DUMP_IMAGE_SOURCE_COMMIT


def _tdx_measure_commit() -> str:
    """The chutes-tdx-measure commit the predictor comes from: the commit of the
    external/chutes-tdx-measure submodule HEAD records, or, in a tree that copies the predictor,
    the commit sources.lock.json names for the copy."""

    gitlink = subprocess.run(
        ["git", "-C", str(ROOT), "ls-tree", "HEAD", "external/chutes-tdx-measure"],
        capture_output=True,
        check=True,
        text=True,
    ).stdout.split()
    if gitlink:
        mode, kind, commit, _path = gitlink
        assert (mode, kind) == ("160000", "commit")
        return commit
    lock = json.loads((ROOT / "sources.lock.json").read_text())
    (measure,) = [
        item for item in lock["sources"] if item["name"] == "chutes-tdx-measure"
    ]
    return measure["commit"]


def test_a_declared_platform_table_document_needs_two_valid_equal_records(
    tmp_path, stub, tree, keys, registry
):
    tool, _log = stub
    body = driver.predict(
        root=tree,
        tool=tool,
        image=IMAGE,
        work=tmp_path / "work",
        gpu_document=SNP_PLATFORM_PROFILE_PATH,
    )
    alpha = _signed(keys["alpha"], body, tmp_path / "a")
    beta = _signed(keys["beta"], body, tmp_path / "b")
    declared = driver.declare(
        body, [beta, alpha], builder_keys=registry, dump_image=IMAGE
    )
    assert declared["status"] == "declared"
    kwargs = dict(root=tree, gpu_document=SNP_PLATFORM_PROFILE_PATH)
    assert driver.check(
        declared, builder_keys=registry, dump_image=IMAGE, **kwargs
    ) == ("declared")
    # Without the registry the grammar, equality, distinct keys and the body still hold.
    assert driver.check(declared, **kwargs) == "declared"
    gamma = _signed(keys["gamma"], body, tmp_path / "g")
    other_body = copy.deepcopy(body)
    other_body["roles"]["chute"]["transcripts"][0]["sha384"] = "0" * 96
    beta_other_body = _signed(keys["beta"], other_body, tmp_path / "bo")
    beta_other_image = _signed(
        keys["beta"], body, tmp_path / "bi", image=IMAGE.replace("a" * 64, "b" * 64)
    )
    tampered = dict(beta, signature=alpha["signature"])
    for pair, message in (
        ([alpha], "exactly two"),
        ([alpha, alpha], "one builder key"),
        ([alpha, gamma], "outside the builder registry"),
        ([alpha, beta_other_body], "not reproduced"),
        ([alpha, beta_other_image], "differ"),
        ([alpha, tampered], "does not verify"),
    ):
        candidate = dict(declared, records=pair)
        with pytest.raises(ValueError, match=message):
            driver.check(candidate, builder_keys=registry, dump_image=IMAGE, **kwargs)
    # Two equal records over another dump image refuse once the image is named.
    alpha_other_image = _signed(
        keys["alpha"], body, tmp_path / "ai", image=IMAGE.replace("a" * 64, "b" * 64)
    )
    with pytest.raises(ValueError, match="made over another lock"):
        driver.check(
            dict(declared, records=[alpha_other_image, beta_other_image]),
            builder_keys=registry,
            dump_image=IMAGE,
            **kwargs,
        )
    # A declared body whose content moved after the records were made refuses.
    moved = copy.deepcopy(declared)
    moved["roles"]["chute"]["transcripts"][0]["sha384"] = "0" * 96
    moved["roles"]["chute"]["token"] = driver.render_token(
        [item["sha384"] for item in moved["roles"]["chute"]["transcripts"]]
    )
    with pytest.raises(ValueError, match="another body|made over another lock"):
        driver.check(moved, **kwargs)
    # Declaring needs the registry and an undeclared body.
    with pytest.raises(driver.PlatformTablesError, match="needs the builder registry"):
        driver.declare(body, [alpha, beta], builder_keys=None, dump_image=IMAGE)
    with pytest.raises(driver.PlatformTablesError, match="already declared"):
        driver.declare(declared, [alpha, beta], builder_keys=registry, dump_image=IMAGE)


def test_the_guard_binds_a_declared_gpu_section_to_the_trees_document(
    tmp_path, stub, tree, keys, registry
):
    tool, _log = stub
    document_path = _write_document(tmp_path / "snp.json", _active_document())
    body = driver.predict(
        root=tree,
        tool=tool,
        image=IMAGE,
        work=tmp_path / "work",
        gpu_document=document_path,
    )
    pair = [
        _signed(keys["alpha"], body, tmp_path / "a"),
        _signed(keys["beta"], body, tmp_path / "b"),
    ]
    declared = driver.declare(body, pair, builder_keys=registry, dump_image=IMAGE)
    assert driver.check(declared, root=tree, gpu_document=document_path) == "declared"
    # Another document (one shape fewer) and the committed inactive one both refuse it.
    fewer = _active_document()
    fewer["profiles"][0]["shapes"] = fewer["profiles"][0]["shapes"][:-1]
    fewer_path = _write_document(tmp_path / "fewer.json", fewer)
    for other, message in (
        (fewer_path, "another SEV-SNP GPU document"),
        (SNP_PLATFORM_PROFILE_PATH, "exactly when the tree's SEV-SNP GPU document"),
    ):
        with pytest.raises(driver.PlatformTablesError, match=message):
            driver.check(declared, root=tree, gpu_document=other)
    shuffled = copy.deepcopy(declared)
    shuffled["gpu"]["shapes"].reverse()
    with pytest.raises(driver.PlatformTablesError, match="differ from the committed"):
        driver.check(shuffled, root=tree, gpu_document=document_path)


def _launch_contract():
    spec = importlib.util.spec_from_file_location(
        "snp_launch_contract_registry",
        ROOT / "guest-tools/scripts/snp-launch-contract.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_platform_table_readers_verify_the_records_under_a_supplied_registry(
    tmp_path, stub, tree, keys, registry, monkeypatch, capsys
):
    """The image pipelines' document readers (``--mode token`` and ``snp-launch-contract.py``)
    check each record's key and signature under the builder registry the build was given
    (``--builder-keys`` or ``CHUTES_RELEASE_BUILDER_KEYS``); without one the guard's own checks
    decide."""
    tool, _log = stub
    body = driver.predict(
        root=tree,
        tool=tool,
        image=IMAGE,
        work=tmp_path / "work",
        gpu_document=SNP_PLATFORM_PROFILE_PATH,
    )
    alpha = _signed(keys["alpha"], body, tmp_path / "a")
    beta = _signed(keys["beta"], body, tmp_path / "b")
    gamma = _signed(keys["gamma"], body, tmp_path / "g")
    declared = driver.declare(
        body, [alpha, beta], builder_keys=registry, dump_image=IMAGE
    )
    token = declared["roles"]["chute"]["token"]
    registry_path = tmp_path / "builders.json"  # the registry fixture's file
    env = driver.records.BUILDER_KEYS_ENV
    context = dict(root=tree, gpu_document=SNP_PLATFORM_PROFILE_PATH)
    files = {}
    for name, pair in (
        ("registered", [alpha, beta]),
        # gamma's key is outside the registry; beta's record under alpha's signature.
        ("unregistered", [alpha, gamma]),
        ("tampered", [alpha, dict(beta, signature=alpha["signature"])]),
    ):
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(dict(declared, records=pair)))
    section = driver.declared_section(
        files["registered"], "chute", builder_keys=registry, **context
    )
    assert section[2] == token
    launch = _launch_contract()
    cmdline = tmp_path / "cmdline"
    cmdline.write_text(f"root=/dev/mapper/verity-root ro {token}\n", encoding="ascii")
    object_kwargs = dict(
        role="chute",
        firmware_sha=declared["firmware"]["cpu"],
        cmdline=cmdline,
        **context,
    )
    assert (
        launch.platform_tables_object(
            platform_tables=files["registered"], builder_keys=registry, **object_kwargs
        )["token"]
        == token
    )
    argv = [
        "--mode",
        "token",
        "--role",
        "chute",
        "--root",
        str(tree),
        "--gpu-document",
        str(SNP_PLATFORM_PROFILE_PATH),
    ]
    for name, message in (
        ("unregistered", "outside the builder registry"),
        ("tampered", "does not verify"),
    ):
        path = files[name]
        # Without a registry the guard's own checks pass ...
        assert driver.declared_section(path, "chute", **context)[2] == token
        assert (
            launch.platform_tables_object(platform_tables=path, **object_kwargs)[
                "token"
            ]
            == token
        )
        monkeypatch.delenv(env, raising=False)
        assert driver.main([*argv, "--file", str(path)]) == 0
        assert capsys.readouterr().out.strip() == token
        # ... and with one every reader refuses: the function, the token mode's flag and its
        # environment variable, and the launch contract's platform_tables producer.
        with pytest.raises(ValueError, match=message):
            driver.declared_section(path, "chute", builder_keys=registry, **context)
        with pytest.raises(ValueError, match=message):
            driver.main(
                [*argv, "--file", str(path), "--builder-keys", str(registry_path)]
            )
        monkeypatch.setenv(env, str(registry_path))
        with pytest.raises(ValueError, match=message):
            driver.main([*argv, "--file", str(path)])
        monkeypatch.delenv(env)
        with pytest.raises(ValueError, match=message):
            launch.platform_tables_object(
                platform_tables=path, builder_keys=registry, **object_kwargs
            )


def test_the_launch_contract_command_passes_the_builder_registry_to_the_tables_producer(
    tmp_path, keys, registry, monkeypatch
):
    """``snp-launch-contract.py --platform-tables`` hands the registry it is given
    (``--builder-keys``, else ``CHUTES_RELEASE_BUILDER_KEYS``) to the platform_tables producer, none
    when neither is set, and refuses ``--builder-keys`` without ``--platform-tables``.
    """
    launch = _launch_contract()
    captured = []

    class _Stop(Exception):
        pass

    def producer(**kwargs):
        captured.append(kwargs["builder_keys"])
        raise _Stop

    monkeypatch.setattr(launch, "platform_tables_object", producer)
    for name in ("vmlinuz", "initrd", "cmdline"):
        (tmp_path / name).write_text(f"{name}\n")
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {
                "schema": "chutes.snp-measure-tool-lock.v1",
                "version": 1,
                "tool_version": "0.0.11",
                "wheel_sha256": "a" * 64,
                "binary_sha256": "b" * 64,
            }
        )
    )
    base = [
        "snp-launch-contract.py",
        "--ovmf",
        str(ROOT / "firmware/OVMF.amdsev.1g.fd"),
        "--kernel",
        str(tmp_path / "vmlinuz"),
        "--initrd",
        str(tmp_path / "initrd"),
        "--cmdline",
        str(tmp_path / "cmdline"),
        "--tool-lock",
        str(lock),
        "--vcpu-type",
        "EPYC-v4",
        "--vmm-type",
        "QEMU",
        "--policy",
        "196608",
        "--role",
        "gpu",
        "--output",
        str(tmp_path / "contract.json"),
    ]
    env = driver.records.BUILDER_KEYS_ENV
    registry_path = tmp_path / "builders.json"  # the registry fixture's file
    tables = ["--platform-tables", str(tmp_path / "platform-tables.json")]
    monkeypatch.delenv(env, raising=False)
    for argv, environment in (
        ([*base, *tables, "--builder-keys", str(registry_path)], None),
        ([*base, *tables], str(registry_path)),
        ([*base, *tables], None),
    ):
        if environment is None:
            monkeypatch.delenv(env, raising=False)
        else:
            monkeypatch.setenv(env, environment)
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(_Stop):
            launch.main()
    assert captured == [registry, registry, None]
    monkeypatch.delenv(env, raising=False)
    monkeypatch.setattr(sys, "argv", [*base, "--builder-keys", str(registry_path)])
    with pytest.raises(ValueError, match="--builder-keys needs --platform-tables"):
        launch.main()
    assert not (tmp_path / "contract.json").exists()


def test_the_command_line_checks_the_committed_file(capsys):
    assert driver.main(["--mode", "check"]) == 0
    # The committed document is declared.
    assert capsys.readouterr().out.strip().endswith(": declared")
    with pytest.raises(SystemExit):
        driver.main(["--mode", "predict"])


def test_the_dump_image_sources_are_those_of_the_commit_that_built_the_declared_digest():
    """The pinned chutes-tdx-measure commit's dump-image sources equal those of 7abf397, whose
    build gave the declared digest (checked when the submodule's history is present)."""
    repo = ROOT / "external/chutes-tdx-measure"
    built = "7abf397db25b55d00e79626fda818d34371ae06f"
    if not (repo / ".git").exists():
        pytest.skip("no chutes-tdx-measure checkout")
    present = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", built + "^{commit}"],
        capture_output=True,
    )
    if present.returncode != 0:
        pytest.skip("the submodule clone does not hold the earlier commit")
    changed = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only", built, DUMP_IMAGE_SOURCE_COMMIT, "--", "platform-predictor"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert changed == ""
