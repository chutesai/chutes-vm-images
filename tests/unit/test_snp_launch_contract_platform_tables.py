"""The launch contract's ``platform_tables`` object.

``snp-launch-contract.py`` emits the object from a declared platform-table document for a managed
build and refuses a mismatched token or firmware file digest; an owner build's contract carries
none. The document inputs are a fake declared document over a synthetic repository root.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.test_snp_sidecar_token import (
    SNP_GPU_DOCUMENT,
    _declared_platform_tables,
    _tree,
    _write,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "guest-tools/scripts"
FIXTURE = ROOT / "tests/fixtures/snp_platform_tables_v1.json"
COMMITTED_PLATFORM_TABLES = ROOT / "guest-tools/snp-platform-tables.26.04.json"
GPU_FIRMWARE = ROOT / "firmware/OVMF.amdsev.1g.fd"
CPU_FIRMWARE = ROOT / "firmware/OVMF.amdsev.fd"
BASE = (
    f"root=/dev/mapper/verity-root verity.roothash={'ab' * 32} fastboot panic=1 "
    "systemd.import_credentials=no systemd.ssh_auto=no ro"
)
MANAGED_PAIR = "lockdown=integrity module.sig_enforce=1"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(SCRIPTS))
launch_contract = _load("snp_launch_contract", SCRIPTS / "snp-launch-contract.py")
provenance = _load("guest_image_provenance", SCRIPTS / "guest-image-provenance.py")
producer = _load(
    "snp_platform_tables_fixture_producer",
    ROOT / "tests/fixtures/regenerate_snp_platform_tables_fixture.py",
)


def _cmdline(tmp_path: Path, line: str) -> Path:
    path = tmp_path / "cmdline"
    path.write_text(line + "\n", encoding="ascii")
    return path


def _contract(firmware_sha: str, cmdline: Path, tables: dict | None) -> dict:
    """A launch contract over ``cmdline`` (the script's fields; synthetic kernel and tool)."""

    document = {
        "firmware_sha256": firmware_sha,
        "vcpu_type": "EPYC-v4",
        "vmm_type": "QEMU",
        "policy": 0x30000,
        "kernel_sha256": "1" * 64,
        "initrd_sha256": "2" * 64,
        "cmdline_sha256": hashlib.sha256(cmdline.read_bytes()).hexdigest(),
        "tool": {
            "name": "sev-snp-measure",
            "version": "0.0.11",
            "wheel_sha256": "3" * 64,
            "binary_sha256": "4" * 64,
        },
        "expected_vmpl": 0,
        "id_key_digest": None,
    }
    if tables is not None:
        document["platform_tables"] = tables
    return document


def _object(tmp_path: Path, root: Path, tables_path: Path, role: str, line: str, firmware):
    return launch_contract.platform_tables_object(
        platform_tables=tables_path,
        role=role,
        firmware_sha=firmware,
        cmdline=_cmdline(tmp_path, line),
        root=root,
        gpu_document=root / SNP_GPU_DOCUMENT,
    )


# --- snp-launch-contract.py emits the platform_tables object ---------------------------------


@pytest.mark.parametrize("role", ["chute", "storage"])
def test_a_managed_cpu_contract_carries_the_roles_platform_tables(tmp_path, role):
    root = _tree(tmp_path)
    document = _declared_platform_tables(root)
    tables_path = _write(tmp_path / "platform-tables.json", document)
    token = document["roles"][role]["token"]
    line = f"{BASE} {MANAGED_PAIR} {token}"
    firmware = document["firmware"]["cpu"]
    tables = _object(tmp_path, root, tables_path, role, line, firmware)
    assert tables == {
        "enforcement": "ovmf-fwcfg-transcript-v1",
        "firmware_sha256": firmware,
        "cmdline": line,
        "transcripts": sorted(
            document["roles"][role]["transcripts"], key=lambda item: item["id"]
        ),
        "token": token,
    }
    contract = _contract(firmware, tmp_path / "cmdline", tables)
    assert provenance.validate_snp_launch_contract(contract) == contract


def test_the_gpu_contract_carries_the_gpu_sections_platform_tables(tmp_path):
    root = _tree(tmp_path, active_gpu=True)
    document = _declared_platform_tables(root, gpu=True)
    tables_path = _write(tmp_path / "platform-tables.json", document)
    token = document["gpu"]["token"]
    line = f"{BASE} management_mode=platform efi=noruntime {token}"
    firmware = document["firmware"]["gpu"]
    tables = _object(tmp_path, root, tables_path, "gpu", line, firmware)
    assert tables["token"] == token and tables["cmdline"] == line
    assert [item["id"] for item in tables["transcripts"]] == sorted(
        item["id"] for item in document["gpu"]["shapes"]
    )
    contract = _contract(firmware, tmp_path / "cmdline", tables)
    assert provenance.validate_snp_launch_contract(contract) == contract


@pytest.mark.parametrize(
    "mutate",
    [
        lambda chute, storage: storage,
        lambda chute, storage: "",
        lambda chute, storage: f"{chute} {chute}",
        lambda chute, storage: chute.rsplit(",", 1)[0],
        lambda chute, storage: f"chutes.platform_tables {chute}",
    ],
    ids=[
        "another-roles-token",
        "no-token",
        "two-tokens",
        "a-truncated-token",
        "the-bare-key-too",
    ],
)
def test_a_mismatched_token_is_refused(tmp_path, mutate):
    root = _tree(tmp_path)
    document = _declared_platform_tables(root)
    tables_path = _write(tmp_path / "platform-tables.json", document)
    tail = mutate(
        document["roles"]["chute"]["token"], document["roles"]["storage"]["token"]
    )
    line = f"{BASE} {MANAGED_PAIR}" + (f" {tail}" if tail else "")
    with pytest.raises(ValueError, match="role's platform-table token"):
        _object(tmp_path, root, tables_path, "chute", line, document["firmware"]["cpu"])


def test_a_mismatched_firmware_digest_or_a_second_line_is_refused(tmp_path):
    root = _tree(tmp_path)
    document = _declared_platform_tables(root)
    tables_path = _write(tmp_path / "platform-tables.json", document)
    firmware = document["firmware"]["cpu"]
    line = f"{BASE} {MANAGED_PAIR} {document['roles']['chute']['token']}"
    # The firmware file's digest must be the document's pin for the role (another firmware's
    # transcripts were predicted for other tables).
    for other in (document["firmware"]["gpu"], "0" * 64):
        with pytest.raises(ValueError, match="declared transcripts' firmware pin"):
            _object(tmp_path, root, tables_path, "chute", line, other)
    # A sidecar of more than one line is refused.
    path = tmp_path / "cmdline"
    path.write_text(f"{line}\n{line}\n", encoding="ascii")
    with pytest.raises(ValueError, match="exactly one line"):
        launch_contract.platform_tables_object(
            platform_tables=tables_path,
            role="chute",
            firmware_sha=firmware,
            cmdline=path,
            root=root,
            gpu_document=root / SNP_GPU_DOCUMENT,
        )


def test_an_undeclared_or_foreign_platform_table_document_is_refused(tmp_path):
    root = _tree(tmp_path)
    document = _declared_platform_tables(root)
    firmware = document["firmware"]["cpu"]
    line = f"{BASE} {MANAGED_PAIR} {document['roles']['chute']['token']}"
    undeclared = copy.deepcopy(document)
    undeclared.update(
        status="not-declared",
        roles={
            role: {"transcripts": [], "token": "not-declared"}
            for role in ("chute", "storage")
        },
        records=[],
    )
    with pytest.raises(ValueError, match="is not-declared"):
        _object(
            tmp_path,
            root,
            _write(tmp_path / "undeclared.json", undeclared),
            "chute",
            line,
            firmware,
        )
    # Transcripts predicted for other firmware pins than the tree's.
    foreign = copy.deepcopy(document)
    foreign["firmware"]["cpu"] = "0" * 64
    with pytest.raises(ValueError, match="differs from the committed firmware pins"):
        _object(
            tmp_path,
            root,
            _write(tmp_path / "foreign.json", foreign),
            "chute",
            line,
            "0" * 64,
        )


# --- the command line of snp-launch-contract.py ------------------------------------------------


def _run(
    tmp_path: Path,
    *extra: str,
    role: str = "gpu",
    ovmf: Path = GPU_FIRMWARE,
    line: str = f"{BASE} management_mode=platform efi=noruntime",
) -> tuple[subprocess.CompletedProcess, Path]:
    for name in ("vmlinuz", "initrd"):
        (tmp_path / name).write_text(f"{name}\n")
    _cmdline(tmp_path, line)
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
    output = tmp_path / "contract.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "snp-launch-contract.py"),
            "--ovmf",
            str(ovmf),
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
            role,
            "--output",
            str(output),
            *extra,
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return result, output


def test_the_committed_platform_table_document_is_declared_and_writes_the_managed_cpu_contract(
    tmp_path,
):
    # The real tree: the document is declared for the chute and storage roles over both declared
    # firmware pins; it carries no gpu section (the committed SEV-SNP GPU document has no active
    # shape), so a managed GPU contract refuses.
    committed = json.loads(COMMITTED_PLATFORM_TABLES.read_bytes())
    assert committed["status"] == "declared" and "gpu" not in committed
    gpu_dir = tmp_path / "gpu"
    gpu_dir.mkdir()
    result, output = _run(gpu_dir, "--platform-tables", str(COMMITTED_PLATFORM_TABLES))
    assert result.returncode != 0
    assert "no SEV-SNP GPU shape is committed: no platform-table token" in result.stderr
    assert not output.exists()
    # A managed chute contract over the committed checked cpu firmware and the chute token.
    token = committed["roles"]["chute"]["token"]
    cpu_dir = tmp_path / "cpu"
    cpu_dir.mkdir()
    written, written_output = _run(
        cpu_dir,
        "--platform-tables",
        str(COMMITTED_PLATFORM_TABLES),
        "--platform-tables-role",
        "chute",
        role="cpu",
        ovmf=CPU_FIRMWARE,
        line=f"{BASE} {MANAGED_PAIR} {token}",
    )
    assert written.returncode == 0, written.stderr
    contract = json.loads(written_output.read_bytes())
    assert contract["firmware_sha256"] == committed["firmware"]["cpu"]
    assert contract["platform_tables"]["token"] == token
    assert (
        contract["platform_tables"]["firmware_sha256"] == committed["firmware"]["cpu"]
    )
    assert provenance.validate_snp_launch_contract(contract) == contract
    # An undeclared document refuses by name.
    undeclared = copy.deepcopy(committed)
    undeclared.update(
        status="not-declared",
        roles={
            role: {"transcripts": [], "token": "not-declared"}
            for role in ("chute", "storage")
        },
        records=[],
    )
    undeclared_path = _write(tmp_path / "undeclared.json", undeclared)
    refused_dir = tmp_path / "undeclared"
    refused_dir.mkdir()
    result, output = _run(refused_dir, "--platform-tables", str(undeclared_path))
    assert result.returncode != 0
    assert "is not-declared" in result.stderr
    assert not output.exists()
    # An owner-shaped run (no document) writes the contract without the object.
    owner_dir = tmp_path / "owner"
    owner_dir.mkdir()
    owner, owner_output = _run(owner_dir)
    assert owner.returncode == 0, owner.stderr
    assert "platform_tables" not in json.loads(owner_output.read_bytes())


@pytest.mark.parametrize(
    ("role", "extra", "message"),
    [
        ("gpu", ("--platform-tables-role", "chute"), "needs --platform-tables"),
        (
            "gpu",
            ("--platform-tables", "platform-tables.json", "--platform-tables-role", "chute"),
            "none for the GPU role",
        ),
        ("cpu", ("--platform-tables", "platform-tables.json"), "chute|storage for the CPU role"),
    ],
    ids=["role-without-tables", "gpu-with-a-role", "cpu-without-a-role"],
)
def test_the_platform_tables_arguments_are_exact(tmp_path, role, extra, message):
    result, output = _run(tmp_path, *extra, role=role)
    assert result.returncode != 0 and message in result.stderr
    assert not output.exists()


# --- validate_snp_launch_contract: the object's exact grammar ---------------------------------


def _fixture() -> dict:
    return json.loads(FIXTURE.read_bytes())


def test_the_platform_tables_fixture_is_its_producers_render():
    assert producer.render(producer.build()) == FIXTURE.read_bytes()
    assert _fixture()["schema"] == "chutes.snp-platform-tables-fixture.v1"


@pytest.mark.parametrize("name", ["cpu-v2-chute", "gpu-v5"])
def test_the_fixture_contracts_validate_and_render_their_tokens(name):
    contract = _fixture()["contracts"][name]
    assert provenance.validate_snp_launch_contract(contract) == contract
    tables = contract["platform_tables"]
    assert tables["token"] == provenance.render_platform_tables_token(
        tables["transcripts"]
    )
    assert tables["cmdline"].split(" ").count(tables["token"]) == 1
    # An owner contract (the same contract without the object) stays valid.
    owner = {key: value for key, value in contract.items() if key != "platform_tables"}
    assert provenance.validate_snp_launch_contract(owner) == owner


@pytest.mark.parametrize(
    "variant",
    _fixture()["malformed"],
    ids=[item["name"] for item in _fixture()["malformed"]],
)
def test_every_malformed_variant_is_refused(variant):
    with pytest.raises(ValueError):
        provenance.validate_snp_launch_contract(variant["contract"])


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("extra-key", "must contain exactly"),
        ("wrong-enforcement", "enforcement is ovmf-fwcfg-transcript-v1"),
        ("unsorted-transcripts", "sorted by unique id"),
        ("cmdline-digest-differs", "is not the contract's cmdline"),
        ("cmdline-over-2033-bytes", "exceeds 2033 bytes"),
        ("cmdline-with-two-tokens", "must carry exactly its token"),
        ("token-does-not-render", "does not render its transcripts"),
        ("firmware-differs", "names another firmware"),
    ],
)
def test_the_named_refusals(name, message):
    (variant,) = [item for item in _fixture()["malformed"] if item["name"] == name]
    with pytest.raises(ValueError, match=message):
        provenance.validate_snp_launch_contract(variant["contract"])


@pytest.mark.parametrize(
    "change",
    [
        lambda line: line.replace(" ", "  ", 1),
        lambda line: " " + line,
        lambda line: line + " ",
    ],
    ids=["a-doubled-space", "a-leading-space", "a-trailing-space"],
)
@pytest.mark.parametrize("name", ["cpu-v2-chute", "gpu-v5"])
def test_a_cmdline_with_an_empty_field_is_refused(name, change):
    """The object's command line is one printable-ASCII line of single-space-separated words, so a
    self-consistent contract (its ``cmdline_sha256`` recomputed, the token still once) whose line has
    an empty field is refused, by this validator and by the Chutes validator's twin.
    """
    contract = copy.deepcopy(_fixture()["contracts"][name])
    line = change(contract["platform_tables"]["cmdline"])
    assert line.split(" ").count(contract["platform_tables"]["token"]) == 1
    contract["platform_tables"]["cmdline"] = line
    contract["cmdline_sha256"] = hashlib.sha256(
        (line + "\n").encode("ascii")
    ).hexdigest()
    with pytest.raises(ValueError, match="must be one ASCII line"):
        provenance.validate_snp_launch_contract(contract)
