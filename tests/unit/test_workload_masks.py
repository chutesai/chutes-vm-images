"""The workload container's device-path masks.

Over a fake sysfs root, ``workload_mask_args`` covers every PCI function and names nothing a
workload needs; only exactly ``"gpu"`` switches the masks off, and the runner calls the helper
once, in ``_deploy_fenced`` only. No host sysfs is read.
"""

import ast
import inspect
import os
from pathlib import Path

import pytest
from chutes_agent import runner as runner_mod
from chutes_agent import workload_masks
from chutes_agent.runner import ChuteRunner
from chutes_agent.workload_identity import WorkloadIdentity
from chutes_agent.workload_masks import workload_mask_args

from tests.unit.test_chute_runner_signed_body import harness_env  # noqa: F401
from tests.unit.test_chute_runner_signed_body import Harness, _body

COLON_FREE = sorted(
    [
        "/proc/bus/pci",
        "/proc/driver/rtc",
        "/proc/partitions",
        "/sys/block",
        "/sys/bus/acpi",
        "/sys/bus/pci",
        "/sys/bus/pnp",
        "/sys/bus/virtio",
        "/sys/class/block",
        "/sys/class/rtc",
        "/sys/dev",
        "/sys/devices/pnp0",
        "/sys/firmware",
    ]
)
COLON_ROOTS = [
    "/sys/devices/LNXSYSTM:00",
    "/sys/devices/pci0000:00",
    "/sys/devices/pci0001:00",
]
NEVER_MASKED = (
    "/sys/devices/system",
    "/sys/devices/virtual",
    "/sys/fs/cgroup",
    "/sys/class/net",
    "/proc/stat",
    "/proc/cpuinfo",
)
HYPERV_FUNCTION = "devices/LNXSYSTM:00/LNXSYBUS:00/ACPI0004:00/MSFT1000:00/guid-1/pci0f59:00/0f59:00:00.0"


def _function(root: Path, relative: str) -> Path:
    function = root / relative
    function.mkdir(parents=True)
    (function / "config").write_bytes(b"\x00" * 64)
    link = root / "bus" / "pci" / "devices" / function.name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(function, link.parent))
    return function


def _tree(root: Path) -> Path:
    """The fake sysfs the mask tests read."""
    q35 = _function(root, "devices/pci0000:00/0000:00:03.0")
    _function(root, "devices/pci0001:00/0001:00:00.0")
    _function(root, HYPERV_FUNCTION)
    (root / "devices/pnp0/00:00/rtc/rtc0").mkdir(parents=True)
    (root / "devices/system/cpu").mkdir(parents=True)
    (root / "devices/system/cpu/online").write_text("0-3\n")
    (root / "devices/virtual/net/lo").mkdir(parents=True)
    vda = q35 / "virtio0" / "block" / "vda"
    vda.mkdir(parents=True)
    (root / "block").mkdir()
    (root / "block" / "vda").symlink_to(os.path.relpath(vda, root / "block"))
    return root


def _split(args):
    masks = [arg for arg in args if arg.startswith("--security-opt=mask=")]
    tmpfs = [arg for arg in args if arg.startswith("--mount=type=tmpfs,")]
    assert len(masks) + len(tmpfs) == len(args), args
    return masks, tmpfs


def _destination(element: str) -> str:
    return element.split("destination=", 1)[1].split(",", 1)[0]


def test_the_cpu_set_over_a_fake_sysfs(tmp_path):
    root = _tree(tmp_path / "sys")
    args = workload_mask_args("cpu", sys_root=root)
    masks, tmpfs = _split(args)
    (mask,) = masks
    listed = mask.split("=", 2)[2].split(":")
    assert listed == COLON_FREE and len(set(listed)) == len(listed)
    assert [_destination(element) for element in tmpfs] == COLON_ROOTS
    for element in tmpfs:
        assert (
            element
            == f"--mount=type=tmpfs,destination={_destination(element)},ro=true,notmpcopyup"
        )
        assert element.endswith(",notmpcopyup")
        assert "tmpcopyup" not in element.replace("notmpcopyup", "")
    masked = set(listed) | set(COLON_ROOTS)
    for link in (root / "bus" / "pci" / "devices").iterdir():
        resolved = (
            "/sys/"
            + Path(os.path.realpath(link)).relative_to(root.resolve()).as_posix()
        )
        assert any(resolved.startswith(path + "/") for path in masked), resolved
    for path in NEVER_MASKED:
        assert all(path not in arg for arg in args), path
    assert args == [mask, *tmpfs]


def test_malformed_paths_raise_and_an_empty_tree_masks_the_colon_free_set(tmp_path):
    for name in ("pci0002,00", "pci=0003"):
        root = _tree(tmp_path / name.replace(",", "c").replace("=", "e"))
        (root / "devices" / name).mkdir()
        with pytest.raises(ValueError):
            workload_mask_args("cpu", sys_root=root)
    acpi_file = tmp_path / "acpi-file"
    (acpi_file / "devices").mkdir(parents=True)
    (acpi_file / "devices" / "LNXSYSTM:00").write_text("not a directory")
    with pytest.raises(ValueError):
        workload_mask_args("cpu", sys_root=acpi_file)
    outside = _tree(tmp_path / "outside")
    stray = tmp_path / "elsewhere" / "0000:09:00.0"
    stray.mkdir(parents=True)
    (outside / "bus" / "pci" / "devices" / "0000:09:00.0").symlink_to(stray)
    with pytest.raises(RuntimeError):
        workload_mask_args("cpu", sys_root=outside)
    empty = tmp_path / "empty"
    empty.mkdir()
    masks, tmpfs = _split(workload_mask_args("cpu", sys_root=empty))
    assert tmpfs == [] and masks == [f"--security-opt=mask={':'.join(COLON_FREE)}"]


def test_only_exactly_gpu_switches_the_masks_off(tmp_path):
    root = _tree(tmp_path / "sys")
    assert workload_mask_args("gpu", sys_root=root) == []
    # Container root adds its own masks there, and no device mask.
    assert workload_mask_args("gpu", sys_root=root, extra=("fs/bpf", "kernel/config")) == [
        "--security-opt=mask=/sys/fs/bpf:/sys/kernel/config"
    ]
    cpu = workload_mask_args("cpu", sys_root=root)
    for value in ("CPU", "", "xyz", "GPU", None, " gpu"):
        assert workload_mask_args(value, sys_root=root) == cpu, value


def test_the_module_root_is_read_at_call_time(tmp_path, monkeypatch):
    root = _tree(tmp_path / "sys")
    monkeypatch.setattr(workload_masks, "SYS_ROOT", str(root))
    assert workload_mask_args("cpu") == workload_mask_args("cpu", sys_root=root)


@pytest.mark.asyncio
async def test_the_create_argv_carries_the_masks_after_seccomp(
    harness_env, tmp_path, attested_identity, launch_signer  # noqa: F811
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    harness.mask_sys_root = _tree(tmp_path / "fake-sys")
    result = await harness.deploy(_body(launch_signer))
    assert result["status"] == "deployed"
    create = harness.podman_run()
    expected = workload_mask_args("cpu", sys_root=harness.mask_sys_root)
    seccomp = next(
        i for i, arg in enumerate(create) if arg.startswith("--security-opt=seccomp=")
    )
    assert create[seccomp + 1 : seccomp + 1 + len(expected)] == expected
    assert sum(arg.startswith("--security-opt=mask=") for arg in create) == 1


def test_the_runner_calls_the_helper_once_in_deploy_fenced():
    """The masks come from the workload identity's ``podman_args``, which ``_deploy_fenced``
    calls once, before the custody and GPU device arguments; it calls the helper once per mode,
    the container-root mode with the extra ``ROOT_MASKS``."""
    source = inspect.getsource(ChuteRunner._deploy_fenced)
    tree = ast.parse("class _T:\n" + source)
    assert not any(
        isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "workload_mask_args"
        for node in ast.walk(tree)
    )
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "podman_args"
    ]
    assert len(calls) == 1
    (call,) = calls
    assert ast.unparse(call) == "identity.podman_args(self.config.compute_type, official=compat)"
    identity_tree = ast.parse(
        "class _T:\n" + inspect.getsource(WorkloadIdentity.podman_args)
    )
    assert sorted(
        ast.unparse(node)
        for node in ast.walk(identity_tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "workload_mask_args"
    ) == [
        "workload_masks.workload_mask_args(compute_type)",
        "workload_masks.workload_mask_args(compute_type, extra=ROOT_MASKS)",
    ]

    def first_line(name):
        return min(
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and (
                getattr(node.func, "attr", None) == name
                or getattr(node.func, "id", None) == name
            )
        )

    assert call.lineno < first_line("prepare_custody")
    assert call.lineno < first_line("_gpu_podman_device_args")
    assert "mask" not in inspect.getsource(ChuteRunner._run_workload_container)
    module = ast.parse(Path(runner_mod.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in module.body
        if isinstance(node, ast.ImportFrom) and node.module == "chutes_agent"
        for alias in node.names
    }
    assert "workload_identity" in imported
