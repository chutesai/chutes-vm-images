"""The pre-service quote (or SEV-SNP report) and its document never leave the guest.

The Chutes validator attests the guest at registration under its own nonce, so the pre-service
binding is local and unsigned: only ``gpu_attestation_gate.py`` names its files, it imports no
network client and no module imports it.
"""

import ast
from pathlib import Path

from chutes_agent import gpu_attestation_gate
from chutes_guest_common import report_data_tags
from tree_files import rglob_following_links

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "src/chutes-agent/chutes_agent/gpu_attestation_gate.py"
LOCAL_NAMES = (
    "pre-service-quote.bin",
    "pre-service-attestation.json",
    "chutes.gpu-pre-service-attestation",
)
SHIPPED_TREES = (
    "src",
    "ansible",
    "host-tools",
    "guest-tools",
    "nvevidence",
    "scripts",
    "docker",
    "utils",
    "local",
    "examples",
    "makefiles",
)
NETWORK_MODULES = {
    "aiohttp",
    "http",
    "httpx",
    "requests",
    "socket",
    "ssl",
    "urllib",
    "urllib3",
    "websockets",
}


def _shipped_text_files():
    for top in SHIPPED_TREES:
        for path in rglob_following_links(ROOT / top):
            if not path.is_file() or {"__pycache__", ".generated"} & set(path.parts):
                continue
            try:
                yield path, path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue


def test_only_the_gate_names_the_pre_service_files_in_any_shipped_tree():
    scanned = 0
    naming: dict[str, set[str]] = {name: set() for name in LOCAL_NAMES}
    for path, text in _shipped_text_files():
        scanned += 1
        for name in LOCAL_NAMES:
            if name in text:
                naming[name].add(path.relative_to(ROOT).as_posix())
    gate = GATE.relative_to(ROOT).as_posix()
    assert scanned > 500
    assert naming == {name: {gate} for name in LOCAL_NAMES}


def test_the_gate_imports_no_network_client_and_no_module_imports_it():
    imported: set[str] = set()
    for node in ast.walk(ast.parse(GATE.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported & NETWORK_MODULES == set()

    importers = sorted(
        path.relative_to(ROOT).as_posix()
        for path in rglob_following_links(ROOT / "src", "*.py")
        if path != GATE and "gpu_attestation_gate" in path.read_text(encoding="utf-8")
    )
    assert importers == []
    unit = (
        ROOT
        / "ansible/guest/roles/gpu-artifact/files/chutes-gpu-attestation-ready.service"
    ).read_text(encoding="utf-8")
    execution = (
        "ExecStart=/opt/chutes-guest/venv/bin/python -m chutes_agent.gpu_attestation_gate"
    )
    assert execution in unit.splitlines()


def test_the_local_check_is_named_a_binding_not_a_verification():
    assert callable(gpu_attestation_gate.bind_pre_service_quote)
    assert not hasattr(gpu_attestation_gate, "verify_quote")
    doc = " ".join((gpu_attestation_gate.bind_pre_service_quote.__doc__ or "").split())
    assert "no signature check" in doc
    assert "validator never receives" in doc


def test_the_gpu_boot_gate_tag_stays_reserved():
    assert "gpu-boot-gate" in report_data_tags.PROTOCOLS
    assert "gpu-boot-gate" in report_data_tags.RESERVED
    assert "gpu-boot-gate" not in report_data_tags.APPLIED
    assert "gpu-boot-gate" not in report_data_tags.DEFINED
