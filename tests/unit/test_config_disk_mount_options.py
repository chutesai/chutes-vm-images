"""The owner image's boot gate mounts the host-authored config disk
``ro,nosuid,nodev,noexec,nosymfollow`` and ext4 only.

``-t ext4`` is the kernel-enforced part: without it the host picks any filesystem the guest kernel
supports. ``run_boot_gate`` creates ``/run/chutes-vm``, so it is not executed here; the argv is
pinned by AST.
"""

import ast
from pathlib import Path

_BOOT = (
    Path(__file__).resolve().parents[2] / "src/chutes-vm-guest/chutes_vm_guest/boot.py"
)


def _mount_calls():
    tree = ast.parse(_BOOT.read_text())
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "run_boot_gate"
    )
    calls = []
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run"
            and node.args
            and isinstance(node.args[0], ast.List)
            and node.args[0].elts
            and isinstance(node.args[0].elts[0], ast.Constant)
            and node.args[0].elts[0].value == "mount"
        ):
            calls.append(node)
    return calls


def test_owner_gate_mounts_the_config_disk_nosymfollow_and_ext4_only():
    calls = _mount_calls()
    assert len(calls) == 1
    elements = calls[0].args[0].elts
    literal = [
        element.value if isinstance(element, ast.Constant) else ast.unparse(element)
        for element in elements
    ]
    assert literal == [
        "mount",
        "-o",
        "ro,nosuid,nodev,noexec,nosymfollow",
        "-t",
        "ext4",
        "/dev/disk/by-label/tdx-config",
        "str(transport)",
    ]
    keywords = {
        keyword.arg: ast.unparse(keyword.value) for keyword in calls[0].keywords
    }
    assert keywords == {"check": "True", "capture_output": "True"}
