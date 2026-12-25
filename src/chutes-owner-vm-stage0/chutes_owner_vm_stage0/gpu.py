"""The NVIDIA driver of a GPU stage 0, and how the owner OS gets it.

A GPU stage 0 carries one driver release in one directory of its measured root, ``TREE`` (role
``owner-vm-stage0-gpu``): NVIDIA's packages unpacked with their own paths (programs, libraries, GPU
firmware), a "driver root" to NVIDIA's container tools. Its kernel modules are the ones Ubuntu signed
for the stage-0 kernel. Before the claim, stage 0 loads the driver and checks the GPUs against the
signed launch (``owner-vm-gpu.service``, ``gpu_launch``). The owner OS gets the same directory read-only
at the same path, so its libraries always match the loaded modules, whatever NVIDIA packages the
owner's image has.

**Why a process crosses the handover.** In confidential mode a GPU whose last user closes it needs a
reset before it works again. ``nvidia-persistenced`` keeps every GPU open, so its unit survives the
soft-reboot (``SurviveFinalKillSignal=yes``, no default dependencies). The unit files are written to
``/run/systemd/system``: ``/run`` is carried into the owner OS, whose systemd then knows the running
service and starts the setup unit below.

**A whole board.** Eight GPUs in Protected-PCIe mode come with their NVSwitches, and the VM's own Fabric
Manager programs the links before any GPU accepts work. Its unit survives in the same way; its
configuration, log and state live in ``/run``, because the root it was started from is gone after the
handover.

In the owner OS, ``chutes-nvidia-setup.service`` runs once per boot: the owner's own ``ldconfig`` (the
tree's directory comes first, before any other NVIDIA libraries of the image) and a CDI description of
the GPUs in ``/run/cdi`` for containers. The image's own persistence daemon and Fabric Manager are
masked in ``/run``, because their version may differ from the loaded driver's; nothing of the owner's
root is removed.
"""

from __future__ import annotations

import signal
import subprocess  # nosec B404 - fixed argv
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from chutes_owner_vm_stage0.integrate import Root

TREE = Path("/usr/lib/chutes-nvidia")
PROGRAMS = "usr/bin"
LIBRARIES = "usr/lib/x86_64-linux-gnu"
FIRMWARE = "lib/firmware"
FABRIC_DATA = "usr/share/nvidia/nvswitch"
VERITY_LOWER = Path("/media/root-ro")
UNIT_DIR = Path("/run/systemd/system")
FIRMWARE_PATH = Path("/sys/module/firmware_class/parameters/path")
DRIVER_GPUS = Path("/proc/driver/nvidia/gpus")
PCI_DEVICES = Path("/sys/bus/pci/devices")
MODULES = ("nvidia", "nvidia-uvm")
# The kernel's part of the driver's confidential mode, which the driver asks for only by an alias. The GPU
# guest loads it first too.
CRYPTO_MODULE = "ecdsa_generic"
PERSISTENCED_UNIT = "chutes-nvidia-persistenced.service"
SETUP_UNIT = "chutes-nvidia-setup.service"
FABRIC_UNIT = "chutes-nvidia-fabricmanager.service"
FABRIC_RUN = Path("/run/chutes-nvidia")
FABRIC_CONFIG = FABRIC_RUN / "fabricmanager.cfg"
# NVIDIA's own configuration with these values: nothing it writes or reads may lie outside /run and the
# tree, and its command port is a socket that only root can open.
FABRIC_SETTINGS = {
    "LOG_FILE_NAME": str(FABRIC_RUN / "fabricmanager.log"),
    "LOG_FILE_MAX_SIZE": "8",
    "LOG_MAX_ROTATE_COUNT": "1",
    "STATE_FILE_NAME": str(FABRIC_RUN / "fabricmanager.state"),
    "TOPOLOGY_FILE_PATH": str(TREE / FABRIC_DATA),
    "FM_CMD_UNIX_SOCKET_PATH": str(FABRIC_RUN / "fabricmanager.sock"),
}
FABRIC_QUERY = (
    "--query-gpu=fabric.state,fabric.status",
    "--format=csv,noheader",
)
FABRIC_TIMEOUT_S = 600
MASKED_OWNER_UNITS = ("nvidia-persistenced.service", "nvidia-fabricmanager.service")
LDCONFIG_FILE = "etc/ld.so.conf.d/00-chutes-nvidia.conf"
SMI_LINK = "usr/local/bin/nvidia-smi"
# The driver binds the GPUs asynchronously after modprobe.
BIND_TIMEOUT_S = 120
# Eight GPUs took four minutes to open on an HGX H200 board.
PERSISTENCED_TIMEOUT_S = 600
# Everything until the result is written; the unit's own limit is behind it. A launch that is valid for a
# shorter time ends the checks this long before its end, so that the validator still hears the reason. Never
# less than a slow good start takes: eight GPUs were checked after 384 s on an HGX H200 board.
CHECKS_TIMEOUT_S = 1440
CHECKS_MARGIN_S = 120
CHECKS_LEAST_S = 420

# The targets that really end the machine stop it; the soft-reboot (shutdown.target) does not.
_FINAL_TARGETS = "reboot.target kexec.target poweroff.target halt.target"
PERSISTENCED_TEXT = f"""[Unit]
Description=NVIDIA persistence daemon of the boot stage
Documentation=man:systemd-soft-reboot.service(8)
DefaultDependencies=no
SurviveFinalKillSignal=yes
IgnoreOnIsolate=yes
Conflicts={_FINAL_TARGETS}
Before={_FINAL_TARGETS}

[Service]
Type=forking
PIDFile=/run/nvidia-persistenced/nvidia-persistenced.pid
Environment=LD_LIBRARY_PATH={TREE}/{LIBRARIES}
ExecStart={TREE}/{PROGRAMS}/nvidia-persistenced --persistence-mode --verbose
TimeoutStartSec={PERSISTENCED_TIMEOUT_S}
"""
FABRIC_TEXT = f"""[Unit]
Description=NVIDIA Fabric Manager of the boot stage
Documentation=man:systemd-soft-reboot.service(8)
DefaultDependencies=no
SurviveFinalKillSignal=yes
IgnoreOnIsolate=yes
After={PERSISTENCED_UNIT}
Conflicts={_FINAL_TARGETS}
Before={_FINAL_TARGETS}

[Service]
Type=forking
PIDFile=/run/nvidia-fabricmanager/nv-fabricmanager.pid
ExecStart={TREE}/{PROGRAMS}/nv-fabricmanager -c {FABRIC_CONFIG}
TimeoutStartSec=720
"""
SETUP_TEXT = f"""[Unit]
Description=Set up the boot stage's NVIDIA driver in this system
DefaultDependencies=no
# systemd's own ldconfig.service writes the same cache: at the same time, one of the two fails.
After=local-fs.target ldconfig.service
Before=sysinit.target
ConditionPathExists=!/etc/chutes-owner-vm/stage0.json

[Service]
Type=oneshot
RemainAfterExit=yes
# The owner's system starts without this unit too: a slow GPU or a full disk only costs what it sets up.
TimeoutStartSec=120
ExecStart=-/sbin/ldconfig
ExecStart=-{TREE}/{PROGRAMS}/nvidia-ctk --quiet cdi generate --driver-root={TREE} --dev-root=/ --nvidia-cdi-hook-path={TREE}/{PROGRAMS}/nvidia-cdi-hook --output=/run/cdi/nvidia.yaml
"""


# The tree's mount in the owner OS stays through a soft-reboot of the owner's: its source is gone, so
# nothing could mount it again. An image with lvm2 has a service that unmounts every device-mapper mount
# when it stops, this one too: its stop does nothing here (systemd refuses the unit without any command).
# The owner's other mounts have units of their own.
DROP_INS = {
    "usr-lib-chutes\\x2dnvidia.mount.d/10-chutes.conf": "[Unit]\nDefaultDependencies=no\n",
    "blk-availability.service.d/10-chutes.conf": "[Service]\nExecStop=\nExecStop=/bin/true\n",
}


class GpuError(RuntimeError):
    pass


class ChecksExpired(BaseException):
    """The start took longer than ``checks_limit``. No check's own ``except Exception`` ends it."""


def checks_limit(verified: dict, *, uptime: float) -> int:
    """The seconds that the checks may take from now on. The launch's age is the one that the boot gate noted
    (``gpu_launch.launch_age``) and what the monotonic clock (``uptime``) ran since then: a step of the wall
    clock changes nothing."""
    claims, noted = verified["claims"], verified["launch_age"]
    issued, end = (
        datetime.fromisoformat(claims[name]) for name in ("issued_at", "expires_at")
    )
    age = noted["seconds"] + uptime - noted["uptime"]
    left = (end - issued).total_seconds() - age - CHECKS_MARGIN_S
    return int(max(CHECKS_LEAST_S, min(CHECKS_TIMEOUT_S, left)))


def _run(argv: list, *, timeout: int = 300, runner: Callable = subprocess.run) -> str:
    try:
        result = runner(
            argv, check=False, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuError(f"could not execute {argv[0]}") from exc
    if result.returncode != 0:
        raise GpuError(
            f"{argv[0]} failed with rc={result.returncode}: "
            f"{(result.stderr or result.stdout)[-1000:]}"
        )
    return result.stdout


def tool(tree: Path, name: str, *arguments: str) -> list:
    """The argv of one of the tree's programs with the tree's own libraries."""
    return [
        "env",
        f"LD_LIBRARY_PATH={tree / LIBRARIES}",
        str(tree / PROGRAMS / name),
        *arguments,
    ]


def gpu_functions(devices: Path = PCI_DEVICES) -> list:
    """The NVIDIA display functions of the VM, as sysfs names them."""
    return _nvidia_functions(devices, "0x03")


def switch_functions(devices: Path = PCI_DEVICES) -> list:
    """The VM's NVSwitches (PCI class "bridge, other")."""
    return _nvidia_functions(devices, "0x0680")


def _nvidia_functions(devices: Path, kind: str) -> list:
    found = []
    for device in sorted(devices.iterdir()):
        try:
            vendor = (device / "vendor").read_text(encoding="ascii").strip()
            wanted = (device / "class").read_text(encoding="ascii").startswith(kind)
        except (OSError, UnicodeDecodeError) as exc:
            raise GpuError(f"PCI function {device.name} is unreadable") from exc
        if vendor == "0x10de" and wanted:
            found.append(device.name)
    return found


def _bound(gpus: Path) -> list:
    return sorted(item.name for item in gpus.iterdir()) if gpus.is_dir() else []


def fabric_config(shipped: str) -> str:
    """NVIDIA's configuration file with ``FABRIC_SETTINGS``; each of them must be a line of it."""
    lines, missing = [], dict(FABRIC_SETTINGS)
    for line in shipped.splitlines():
        key = line.partition("=")[0].strip()
        lines.append(f"{key}={missing.pop(key)}" if key in missing else line)
    if missing:
        raise GpuError(f"the Fabric Manager has no setting {sorted(missing)}")
    return "\n".join(lines) + "\n"


def start_fabric(
    tree: Path, gpus: int, switches: int, *, runner, monotonic, sleep, run_dir: Path
) -> None:
    """Start the Fabric Manager and wait until every GPU is registered on the NVLink fabric."""
    for name in (run_dir, run_dir.with_name("nvidia-fabricmanager")):
        name.mkdir(mode=0o700, parents=True, exist_ok=True)
    shipped = (tree / FABRIC_DATA / "fabricmanager.cfg").read_text(encoding="utf-8")
    config = run_dir / FABRIC_CONFIG.name
    config.write_text(fabric_config(shipped), encoding="utf-8")
    config.chmod(0o600)
    nodes = ["-s", "-c", "255"]
    for minor in range(switches):
        nodes += ["-c", str(minor)]
    _run(tool(tree, "nvidia-modprobe", *nodes), runner=runner)
    _run(["systemctl", "start", FABRIC_UNIT], runner=runner, timeout=780)
    deadline = monotonic() + FABRIC_TIMEOUT_S
    while True:
        output = _run(tool(tree, "nvidia-smi", *FABRIC_QUERY), runner=runner)
        states = [line.strip() for line in output.splitlines() if line.strip()]
        if states == ["Completed, Success"] * gpus:
            return
        if monotonic() >= deadline:
            raise GpuError(f"the NVLink fabric is not ready: {states}")
        sleep(5)


def write_units(directory: Path = UNIT_DIR, *, fabric: bool = False) -> None:
    """The units both systems know, in the ``/run`` they share."""
    directory.mkdir(mode=0o755, parents=True, exist_ok=True)
    wants = directory / "sysinit.target.wants"
    wants.mkdir(mode=0o755, exist_ok=True)
    units = [(PERSISTENCED_UNIT, PERSISTENCED_TEXT), (SETUP_UNIT, SETUP_TEXT)]
    if fabric:
        units.append((FABRIC_UNIT, FABRIC_TEXT))
    for name, text in units:
        path = directory / name
        path.write_text(text, encoding="ascii")
        path.chmod(0o644)
    for name, text in DROP_INS.items():
        drop_in = directory / name
        drop_in.parent.mkdir(mode=0o755, exist_ok=True)
        drop_in.write_text(text, encoding="ascii")
        drop_in.chmod(0o644)
    link = wants / SETUP_UNIT
    link.unlink(missing_ok=True)
    link.symlink_to(f"../{SETUP_UNIT}")
    for name in MASKED_OWNER_UNITS:
        mask = directory / name
        mask.unlink(missing_ok=True)
        mask.symlink_to("/dev/null")


def start(
    *,
    runner: Callable = subprocess.run,
    tree: Path = TREE,
    firmware_path: Path = FIRMWARE_PATH,
    driver_gpus: Path = DRIVER_GPUS,
    pci_devices: Path = PCI_DEVICES,
    unit_dir: Path = UNIT_DIR,
    fabric_run: Path = FABRIC_RUN,
    monotonic: Callable = time.monotonic,
    sleep: Callable = time.sleep,
    stage: Callable[[str], None] = lambda _name: None,
) -> int:
    """Load the driver, open every GPU and keep it open; the number of GPUs. ``stage`` hears each step."""
    stage("gpu.devices")
    functions = gpu_functions(pci_devices)
    if not functions:
        raise GpuError("the VM has no NVIDIA GPU")
    switches = switch_functions(pci_devices)
    # The kernel looks here first, in stage 0 and, through the same path, in the owner OS.
    firmware_path.write_text(str(tree / FIRMWARE), encoding="ascii")
    stage("gpu.driver")
    for module in (CRYPTO_MODULE, *MODULES):
        _run(["modprobe", module], runner=runner)
    stage("gpu.bound")
    deadline = monotonic() + BIND_TIMEOUT_S
    while _bound(driver_gpus) != functions:
        if monotonic() >= deadline:
            raise GpuError(
                f"the driver holds {_bound(driver_gpus)} of the VM's GPUs {functions}"
            )
        sleep(1)
    stage("gpu.persistence")
    # The device nodes: the control node, one per GPU, unified memory. No NVIDIA program of the
    # owner OS has to create one.
    nodes = ["-c", "255"]
    for minor in range(len(functions)):
        nodes += ["-c", str(minor)]
    _run(tool(tree, "nvidia-modprobe", *nodes), runner=runner)
    # With -u the tool makes the unified-memory nodes instead of the GPUs' ones.
    _run(tool(tree, "nvidia-modprobe", "-u", "-c", "0"), runner=runner)
    write_units(unit_dir, fabric=bool(switches))
    _run(["systemctl", "daemon-reload"], runner=runner)
    _run(
        ["systemctl", "start", PERSISTENCED_UNIT],
        runner=runner,
        timeout=PERSISTENCED_TIMEOUT_S + 60,
    )
    if switches:
        stage("gpu.links")
        start_fabric(
            tree,
            len(functions),
            len(switches),
            runner=runner,
            monotonic=monotonic,
            sleep=sleep,
            run_dir=fabric_run,
        )
    return len(functions)


def fabric_manager_active(*, runner: Callable = subprocess.run) -> bool:
    argv = ["systemctl", "show", "--property=ActiveState", "--value", FABRIC_UNIT]
    return _run(argv, runner=runner).strip() == "active"


def tree_source(tree: Path = TREE, lower: Path = VERITY_LOWER) -> Path:
    """The driver tree from the verity lower tree (never the writable overlay)."""
    candidate = lower / tree.relative_to("/")
    return candidate if candidate.is_dir() else tree


def offer(root: Root, tree: Path = TREE) -> None:
    """The two small edits that make the owner OS find the tree. A root that takes neither (a full disk,
    a symlink in the way) still starts: its GPUs then need the tree's full paths."""
    line = f"# Written by the boot stage.\n{tree / LIBRARIES}\n".encode("ascii")
    try:
        if root.read(LDCONFIG_FILE) != line:
            root.write(LDCONFIG_FILE, line)
        if not root.exists(SMI_LINK):
            root.symlink(str(tree / PROGRAMS / "nvidia-smi"), SMI_LINK)
    except (OSError, ValueError) as exc:
        print(f"owner-vm gpu: the owner root keeps its own setup: {exc}", flush=True)


async def hand_over(
    nextroot: Path,
    run_command,
    *,
    tree: Path = TREE,
    lower: Path = VERITY_LOWER,
) -> None:
    """The handover step of a GPU VM (nothing without a driver tree): the tree read-only at its own path
    in the owner root, its libraries first in the owner's linker configuration, ``nvidia-smi`` on the
    PATH. The GPUs accept work since the registration.
    """
    source = tree_source(tree, lower)
    if not source.is_dir():
        return
    with Root(str(nextroot)) as root:
        with root.directory(str(tree.relative_to("/")), create=True) as directory:
            await run_command(
                [
                    "mount",
                    "--bind",
                    "-o",
                    "ro",
                    str(source),
                    f"/proc/self/fd/{directory}",
                ],
                pass_fds=(directory,),
            )
        offer(root, tree)


def main(argv: Optional[list] = None) -> int:
    if (sys.argv[1:] if argv is None else argv) != ["start"]:
        print("usage: gpu start", file=sys.stderr)
        return 2
    from chutes_owner_vm_stage0 import backend_bm, gpu_launch
    from chutes_vm_guest.boot import startup_status

    step, limit = "gpu.launch", CHECKS_TIMEOUT_S

    def stage(name: str) -> None:
        nonlocal step
        step = name
        startup_status(name)

    def expire(_signal, _frame):
        raise ChecksExpired(f"the checks took longer than {limit} s")

    failure = None
    signal.signal(signal.SIGALRM, expire)
    try:
        verified = backend_bm.load_verified()
        limit = checks_limit(verified, uptime=time.monotonic())
        signal.alarm(limit)  # on the monotonic clock too
        step = "gpu.devices"
        count = start(stage=stage)
        gpu_launch.check_gpus(verified["claims"], stage=stage)
        print(f"owner-vm gpu: {count} GPU(s) checked against the launch", flush=True)
    except (Exception, ChecksExpired) as exc:  # noqa: BLE001 - told to the validator, then the VM resets
        failure = gpu_launch.failure_code(step, exc)
        print(f"owner-vm gpu: {step}: {exc}", file=sys.stderr, flush=True)
    finally:
        signal.alarm(0)
    # The serving process has the network and this boot's identity (backend_bm.BareMetalBackend.start).
    gpu_launch.record_result(backend_bm.SECRETS, failure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
