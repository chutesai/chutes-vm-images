"""The per-guest container scratch runs the integrity helper before mkfs and mount.

Text and order checks over ``roles/dm-verity/files/chutes-scratch-setup`` (every dm-verity image
class).
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "ansible/guest/roles/dm-verity/files/chutes-scratch-setup"
HELPER = (
    'if ! out=$(/opt/chutes-guest/venv/bin/python -B -m chutes_guest_common.ephemeral_volume --device "$SCRATCH" '
    "--mapper chutes-scratch $TAGS_FLAG 2>&1); then"
)


def _lines():
    return SCRIPT.read_text(encoding="utf-8").splitlines()


def _index(lines, predicate, what):
    matches = [number for number, line in enumerate(lines) if predicate(line)]
    assert len(matches) == 1, f"{what}: {matches}"
    return matches[0]


def test_scratch_script_has_no_plain_mode_and_runs_mkfs_after_the_helper():
    text = SCRIPT.read_text(encoding="utf-8")
    lines = _lines()
    assert "--type plain" not in text
    assert "keyfile-size" not in text
    helper = _index(lines, lambda line: line.strip() == HELPER, "helper line")
    mkfs = _index(lines, lambda line: "mkfs.ext4" in line and "out=$(" in line, "mkfs")
    mount = _index(
        lines, lambda line: line.lstrip().startswith("if ! out=$(mount "), "mount"
    )
    assert helper < mkfs < mount
    # A checked call, never exec: an exec would replace the shell and skip mkfs/mount.
    for line in lines[:mkfs]:
        assert not line.lstrip().startswith("exec"), line
    assert lines[helper + 1].strip() == 'log "FAILED: ephemeral volume: ${out}"'
    assert lines[helper + 2].strip() == "exit 1"
    # Both device-mapper targets are loaded best-effort before the helper runs.
    dm_crypt = _index(
        lines,
        lambda line: line.strip() == "if modprobe dm_crypt 2>/dev/null; then",
        "dm_crypt",
    )
    dm_integrity = _index(
        lines,
        lambda line: line.strip() == "if modprobe dm_integrity 2>/dev/null; then",
        "dm_integrity",
    )
    assert dm_crypt < dm_integrity < helper


def test_scratch_mkfs_and_mount_options_are_exact():
    lines = _lines()
    mkfs = next(line for line in lines if "mkfs.ext4" in line and "out=$(" in line)
    options = re.search(r"mkfs\.ext4 (.*) /dev/mapper/chutes-scratch", mkfs).group(1)
    # Only lazy_itable_init=0 joins the base mkfs options.
    assert options == "-q -F -O project,quota -E quotatype=prjquota,lazy_itable_init=0"
    mount = next(
        line for line in lines if line.lstrip().startswith("if ! out=$(mount ")
    )
    assert (
        re.search(
            r"mount -o (\S+) /dev/mapper/chutes-scratch /var/lib/containers", mount
        ).group(1)
        == "nosuid,nodev,prjquota,errors=remount-ro"
    )
    # podman executes layers from the store: never noexec.
    assert "noexec" not in mount


def test_scratch_script_header_states_the_integrity_boundary():
    header = "\n".join(line for line in _lines()[:20] if line.startswith("#"))
    for phrase in (
        "aes-xts-plain64 + hmac(sha256)",
        "detached header",
        "per-boot",
        "No freshness within a\n# boot",
        "guest memory only",
        "tampering reads as EIO",
    ):
        assert phrase in header, phrase


def test_scratch_script_is_valid_posix_shell():
    result = subprocess.run(["sh", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_every_venv_python_call_writes_no_bytecode():
    """The helper runs before rtmr3-extend.service measures /opt/chutes-guest/src strictly (the GPU
    images), so a __pycache__ written there would be a file with no baked hash, which powers the
    guest off. Every venv Python call runs with -B, as apply-config-volume.sh's parser does."""
    calls = [line for line in _lines() if "/opt/chutes-guest/venv/bin/python" in line and not line.lstrip().startswith("#")]
    assert calls, "no venv Python call found"
    for line in calls:
        assert "/opt/chutes-guest/venv/bin/python -B " in line, line


# A GCP data disk named chutes-scratch, when present, is the scratch (no image this repository
# builds installs the udev rule that names it) -------------------------------------------------

UNIT = ROOT / "ansible/guest/roles/dm-verity/files/chutes-scratch.service"
DATA_DISK = "/dev/disk/by-id/google-chutes-scratch"


def test_scratch_script_takes_the_gcp_data_disk_ahead_of_the_partition():
    lines = _lines()
    settle = _index(
        lines,
        lambda line: line.strip() == "udevadm settle --timeout=30 2>/dev/null || true",
        "the first settle",
    )
    loop = _index(lines, lambda line: line.startswith("while "), "the source loop")
    virtio = _index(
        lines,
        lambda line: line.strip()
        == "if [ -b /dev/disk/by-id/virtio-chutes-storage ]; then",
        "virtio",
    )
    gpu = _index(
        lines,
        lambda line: line.strip()
        == "if [ -f /etc/chutes-gpu/artifact-source.json ]; then",
        "gpu",
    )
    data = _index(
        lines, lambda line: line.strip() == f"if [ -b {DATA_DISK} ]; then", "data disk"
    )
    partition = _index(
        lines,
        lambda line: line.strip()
        == "if [ -b /dev/disk/by-partlabel/chutes-scratch ]; then",
        "partition",
    )
    blkid = _index(
        lines, lambda line: "blkid -t PARTLABEL=chutes-scratch" in line, "blkid"
    )
    assert settle < loop < virtio < gpu < data < partition < blkid
    assert lines[data + 1].strip() == f'SCRATCH="{DATA_DISK}"'
    assert lines[data + 2].strip() == "break"
    header = "\n".join(line for line in lines[:loop] if line.startswith("#"))
    assert "google-chutes-scratch" in header


def test_scratch_unit_orders_after_the_coldplug_trigger():
    after = [
        line.split("=", 1)[1].split()
        for line in UNIT.read_text(encoding="utf-8").splitlines()
        if line.startswith("After=")
    ]
    assert after == [
        ["systemd-udevd.service", "systemd-udev-trigger.service", "local-fs.target"]
    ]


def _stubbed_script(tmp_path: Path):
    """The script with its device paths moved under ``tmp_path`` (block-device tests read as
    existence tests) and every external command a stub that logs its argv."""
    dev = tmp_path / "dev"
    bin_dir = tmp_path / "bin"
    log = tmp_path / "calls.log"
    bin_dir.mkdir()
    text = SCRIPT.read_text(encoding="utf-8")
    for old, new in (
        ("/dev/disk/", f"{dev}/disk/"),
        ("/etc/chutes-gpu/", f"{tmp_path}/etc/chutes-gpu/"),
        ("/opt/chutes-guest/venv/bin/python", f"{bin_dir}/python"),
        ("/var/lib/containers", f"{tmp_path}/containers"),
        ("[ -b ", "[ -e "),
        ("[ ! -b ", "[ ! -e "),
    ):
        text = text.replace(old, new)
    script = tmp_path / "chutes-scratch-setup"
    script.write_text(text, encoding="utf-8")
    for name in (
        "modprobe",
        "udevadm",
        "blkid",
        "lsblk",
        "mkfs.ext4",
        "mount",
        "install",
        "python",
    ):
        stub = bin_dir / name
        stub.write_text(
            f'#!/bin/sh\necho "{name} $*" >> {log}\nexit 0\n', encoding="utf-8"
        )
        stub.chmod(0o755)
    blockdev = bin_dir / "blockdev"
    blockdev.write_text(
        f'#!/bin/sh\necho "blockdev $*" >> {log}\necho 0\n', encoding="utf-8"
    )
    blockdev.chmod(0o755)
    return script, dev, bin_dir, log


def _run_with(tmp_path: Path, present: tuple, gpu: bool = False, env=None):
    script, dev, bin_dir, log = _stubbed_script(tmp_path)
    for relative in present:
        path = dev / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    if gpu:
        source = tmp_path / "etc/chutes-gpu/artifact-source.json"
        source.parent.mkdir(parents=True)
        source.write_text("{}")
    result = subprocess.run(
        ["sh", str(script)],
        capture_output=True,
        text=True,
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", **(env or {})},
        check=False,
        timeout=60,
    )
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return result, calls, dev


def _helper_device(calls):
    (helper,) = [call for call in calls if call.startswith("python ")]
    return helper.split("--device ", 1)[1].split()[0]


def test_scratch_script_prefers_the_data_disk_when_the_partition_is_also_there(
    tmp_path,
):
    result, calls, dev = _run_with(
        tmp_path,
        ("disk/by-id/google-chutes-scratch", "disk/by-partlabel/chutes-scratch"),
    )
    assert result.returncode == 0, result.stderr
    assert _helper_device(calls) == f"{dev}/disk/by-id/google-chutes-scratch"
    assert f"scratch device = {dev}/disk/by-id/google-chutes-scratch" in result.stderr
    # the queue is drained before any source is considered
    assert calls[2] == "udevadm settle --timeout=30"


def test_scratch_script_takes_the_partition_without_a_data_disk(tmp_path):
    result, calls, dev = _run_with(tmp_path, ("disk/by-partlabel/chutes-scratch",))
    assert result.returncode == 0, result.stderr
    assert _helper_device(calls) == f"{dev}/disk/by-partlabel/chutes-scratch"
    # Podman's root-owned image-copy directory is made on the scratch after its mount.
    mounted = next(i for i, call in enumerate(calls) if call.startswith("mount "))
    assert calls[mounted + 1:] == [
        f"install -d -m 0711 -o root -g root {tmp_path}/containers/tmp"
    ]


def test_scratch_script_keeps_the_l0_disk_first(tmp_path):
    result, calls, dev = _run_with(
        tmp_path,
        (
            "disk/by-id/virtio-chutes-storage",
            "disk/by-id/google-chutes-scratch",
            "disk/by-partlabel/chutes-scratch",
        ),
    )
    assert result.returncode == 0, result.stderr
    assert _helper_device(calls) == f"{dev}/disk/by-id/virtio-chutes-storage"


def test_a_gpu_image_never_takes_the_data_disk(tmp_path):
    result, calls, _dev = _run_with(
        tmp_path, ("disk/by-id/google-chutes-scratch",), gpu=True
    )
    assert result.returncode == 1
    assert not [call for call in calls if call.startswith("python ")]
    assert "google-chutes-scratch disk" in result.stderr


# CHUTES_SCRATCH_TAGS=memory keeps the integrity tags in guest memory --------------------------


def _helper_call(calls):
    (helper,) = [call for call in calls if call.startswith("python ")]
    return helper.split()


def test_without_the_variable_the_helper_keeps_the_tags_on_disk(tmp_path):
    result, calls, dev = _run_with(tmp_path, ("disk/by-partlabel/chutes-scratch",))
    assert result.returncode == 0, result.stderr
    assert _helper_call(calls) == [
        "python",
        "-B",
        "-m",
        "chutes_guest_common.ephemeral_volume",
        "--device",
        f"{dev}/disk/by-partlabel/chutes-scratch",
        "--mapper",
        "chutes-scratch",
    ]
    assert "modprobe loop" not in calls
    assert "guest memory" not in result.stderr


def test_memory_mode_passes_the_tags_flag_and_loads_loop_best_effort(tmp_path):
    result, calls, dev = _run_with(
        tmp_path,
        ("disk/by-id/google-chutes-scratch",),
        env={"CHUTES_SCRATCH_TAGS": "memory"},
    )
    assert result.returncode == 0, result.stderr
    assert _helper_call(calls) == [
        "python",
        "-B",
        "-m",
        "chutes_guest_common.ephemeral_volume",
        "--device",
        f"{dev}/disk/by-id/google-chutes-scratch",
        "--mapper",
        "chutes-scratch",
        "--in-memory-tags",
    ]
    assert calls.index("modprobe loop") < calls.index("modprobe dm_crypt")
    assert "integrity tags in guest memory" in result.stderr
    # mkfs and mount still run on the top mapping, after the helper
    helper = next(i for i, call in enumerate(calls) if call.startswith("python "))
    assert calls[helper + 1].startswith("mkfs.ext4 ")
    assert calls[helper + 1].endswith(" /dev/mapper/chutes-scratch")


@pytest.mark.parametrize("value", ["Memory", "memory ", "disk", "1", "memory,disk"])
def test_any_other_tags_value_refuses_before_anything_runs(tmp_path, value):
    result, calls, _dev = _run_with(
        tmp_path,
        ("disk/by-partlabel/chutes-scratch",),
        env={"CHUTES_SCRATCH_TAGS": value},
    )
    assert result.returncode == 1
    assert calls == []
    assert "FAILED: CHUTES_SCRATCH_TAGS=" in result.stderr


def test_the_header_states_both_modes():
    header = "\n".join(line for line in _lines()[:30] if line.startswith("#"))
    for phrase in (
        "CHUTES_SCRATCH_TAGS=memory",
        "tags in guest memory",
        "No freshness within a",
        "32 bytes per 4 KiB block written",
    ):
        assert phrase in header, phrase
