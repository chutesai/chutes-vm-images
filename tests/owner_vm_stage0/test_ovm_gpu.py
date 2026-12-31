"""The NVIDIA driver of a GPU stage 0: the start, the units that cross the handover, the owner root and the role."""

import errno
import re
import subprocess  # nosec B404 - the fixed systemd argvs below
import time

import pytest
import yaml
from chutes_owner_vm_stage0 import backend_bm, gpu, gpu_launch, handover
from chutes_vm_guest import boot

from .conftest import REPO_ROOT
from .test_ovm_integrate import owner_root

GUEST = REPO_ROOT / "ansible/guest"
ROLES = GUEST / "roles"
ROLE = ROLES / "owner-vm-stage0-gpu"
GPU = "0000:01:00.0"
START = gpu.start
# The lines of NVIDIA's file that matter here.
FABRIC_CFG = """# comment
LOG_FILE_NAME=/var/log/fabricmanager.log
LOG_FILE_MAX_SIZE=1024
LOG_MAX_ROTATE_COUNT=3
DAEMONIZE=1
STATE_FILE_NAME=/tmp/fabricmanager.state
FM_CMD_UNIX_SOCKET_PATH=
TOPOLOGY_FILE_PATH=/usr/share/nvidia/nvswitch
"""


def _pci(tmp_path, *functions):
    devices = tmp_path / "pci"
    for name, vendor, kind in functions:
        (devices / name).mkdir(parents=True)
        (devices / name / "vendor").write_text(vendor + "\n")
        (devices / name / "class").write_text(kind + "\n")
    return devices


class Driver:
    """A machine whose driver binds ``bound`` GPUs on modprobe; every command is recorded."""

    def __init__(self, tmp_path, *, gpus=(GPU,), bound=None, fail=(), switches=0, fabric=()):
        self.calls, self.now, self.fail = [], 0, fail
        self.fabric, self.fabric_run = list(fabric), tmp_path / "run/chutes-nvidia"
        self.tree = tmp_path / "tree"
        (self.tree / gpu.FABRIC_DATA).mkdir(parents=True)
        (self.tree / gpu.FABRIC_DATA / "fabricmanager.cfg").write_text(FABRIC_CFG)
        self.bound = gpus if bound is None else bound
        self.procfs = tmp_path / "proc-gpus"
        self.firmware = tmp_path / "firmware-path"
        self.firmware.write_text("")
        self.units = tmp_path / "units"
        self.devices = _pci(
            tmp_path,
            ("0000:00:01.0", "0x1af4", "0x010000"),
            *((name, "0x10de", "0x030200") for name in gpus),
            *((f"0000:c{n}:00.0", "0x10de", "0x068000") for n in range(1, switches + 1)),
        )

    def run(self, argv, **kwargs):
        assert kwargs["check"] is False
        self.calls.append(argv)
        if argv[:2] == ["modprobe", "nvidia"]:
            assert self.firmware.read_text() == str(self.tree / "lib/firmware")
            for name in self.bound:
                (self.procfs / name).mkdir(parents=True)
        failed = any(word in argv for word in self.fail)
        output = ""
        if gpu.FABRIC_QUERY[0] in argv:
            output = self.fabric.pop(0) if len(self.fabric) > 1 else self.fabric[0]
        return subprocess.CompletedProcess(argv, int(failed), output, "broken")

    def sleep(self, seconds):
        self.now += seconds

    def start(self, stage=lambda _name: None):
        return START(
            stage=stage,
            runner=self.run,
            tree=self.tree,
            fabric_run=self.fabric_run,
            firmware_path=self.firmware,
            driver_gpus=self.procfs,
            pci_devices=self.devices,
            unit_dir=self.units,
            monotonic=lambda: self.now,
            sleep=self.sleep,
        )


def _programs(calls):
    """The recorded commands without the tree's library and program paths."""
    lines = (" ".join(argv[2:] if argv[0] == "env" else argv) for argv in calls)
    return [re.sub(r"/\S+/usr/bin/", "", line) for line in lines]


def test_the_start_loads_and_opens_in_order(tmp_path):
    driver = Driver(tmp_path)
    assert driver.start() == 1
    assert _programs(driver.calls) == [
        "modprobe ecdsa_generic",
        "modprobe nvidia",
        "modprobe nvidia-uvm",
        "nvidia-modprobe -c 255 -c 0",
        "nvidia-modprobe -u -c 0",
        "systemctl daemon-reload",
        "systemctl start chutes-nvidia-persistenced.service",
    ]
    for argv in driver.calls:
        if argv[0] == "env":
            assert argv[1] == f"LD_LIBRARY_PATH={driver.tree}/usr/lib/x86_64-linux-gnu"
    assert not (driver.units / gpu.FABRIC_UNIT).exists()


def test_every_gpu_gets_its_device_node(tmp_path):
    names = tuple(f"0000:{bus:02x}:00.0" for bus in range(1, 9) if bus != 5)
    driver = Driver(tmp_path, gpus=names)
    assert driver.start() == 7
    assert "nvidia-modprobe -c 255 -c 0 -c 1 -c 2 -c 3 -c 4 -c 5 -c 6" in _programs(
        driver.calls
    )


@pytest.mark.parametrize(
    "machine, message",
    [
        ({"gpus": ()}, "has no NVIDIA GPU"),
        ({"bound": ()}, "the driver holds"),
        ({"fail": ("nvidia",)}, "modprobe failed"),
        ({"fail": (gpu.PERSISTENCED_UNIT,)}, "systemctl failed"),
    ],
)
def test_a_machine_that_is_not_as_expected_stops_the_start(tmp_path, machine, message):
    with pytest.raises(gpu.GpuError, match=re.escape(message)):
        Driver(tmp_path, **machine).start()


BOARD = tuple(f"0000:{bus}:00.0" for bus in ("81", "82", "83", "84", "a1", "a2", "a3", "a4"))
LINKED = "Completed, Success\n" * 8


def test_a_whole_board_starts_its_fabric_manager_and_waits_for_the_links(tmp_path):
    joining = "Completed, Success\n" * 7 + "In Progress, N/A\n"
    driver = Driver(tmp_path, gpus=BOARD, switches=4, fabric=[joining, LINKED])
    assert driver.start() == 8
    assert _programs(driver.calls)[-5:] == [
        "systemctl start chutes-nvidia-persistenced.service",
        "nvidia-modprobe -s -c 255 -c 0 -c 1 -c 2 -c 3",
        "systemctl start chutes-nvidia-fabricmanager.service",
        "nvidia-smi --query-gpu=fabric.state,fabric.status --format=csv,noheader",
        "nvidia-smi --query-gpu=fabric.state,fabric.status --format=csv,noheader",
    ]
    config = (driver.fabric_run / "fabricmanager.cfg").read_text().splitlines()
    assert "DAEMONIZE=1" in config
    assert "TOPOLOGY_FILE_PATH=/usr/lib/chutes-nvidia/usr/share/nvidia/nvswitch" in config
    # What it writes lies in /run: the root it was started from is gone after the handover.
    for line in config:
        key, _, value = line.partition("=")
        assert not value.startswith("/") or value.startswith(("/run/chutes-nvidia/", "/usr/lib/chutes-nvidia/"))


def test_a_board_whose_links_do_not_come_up_stops_the_start(tmp_path):
    driver = Driver(tmp_path, gpus=BOARD, switches=4, fabric=["Not Started, N/A\n" * 8])
    with pytest.raises(gpu.GpuError, match="NVLink fabric is not ready"):
        driver.start()
    assert driver.now >= gpu.FABRIC_TIMEOUT_S


def test_a_configuration_without_a_setting_we_need_is_refused():
    with pytest.raises(gpu.GpuError, match="STATE_FILE_NAME"):
        gpu.fabric_config(FABRIC_CFG.replace("STATE_FILE_NAME", "STATE_FILE"))


def _launch(length, age, uptime=50):
    """A launch that the boot gate saw ``age`` seconds after its issue and ``uptime`` seconds after the boot."""
    end = f"2026-12-25T04:{length // 60:02}:{length % 60:02}Z"
    claims = {"issued_at": "2026-12-25T04:00:00Z", "expires_at": end}
    return {"claims": claims, "launch_age": {"seconds": age, "uptime": uptime}}


# The validator's lengths: 900 s and one more per GiB, for one H200 and for eight.
@pytest.mark.parametrize("length, limit", [(1124, 764), (2692, 1440)])
def test_the_checks_end_two_minutes_before_their_launch(length, limit):
    # 200 s after its issue, and 40 s after the boot gate.
    assert gpu.checks_limit(_launch(length, 200), uptime=90) == limit
    # The gate's clock was wrong within the launch's times: a good start is never cut, nor the limit stretched.
    limits = [gpu.checks_limit(_launch(length, age), uptime=90) for age in range(length)]
    assert min(limits) == limits[-1] == 420 and max(limits) == limits[0] == min(1440, length - 160)


@pytest.mark.parametrize(
    "machine, step, code",
    [
        ({"gpus": ()}, "gpu.devices", "gpu_missing"),
        ({"fail": ("nvidia",)}, "gpu.driver", "gpu_driver_failed"),
        ({"bound": ()}, "gpu.bound", "gpu_missing"),
        ({"fail": (gpu.PERSISTENCED_UNIT,)}, "gpu.persistence", "gpu_driver_failed"),
        (
            {"gpus": BOARD, "switches": 4, "fabric": ["Not Started, N/A\n" * 8]},
            "gpu.links",
            "gpu_links_down",
        ),
    ],
)
def test_a_failed_start_leaves_its_code_for_the_validator(
    tmp_path, monkeypatch, capsys, machine, step, code
):
    driver, steps = Driver(tmp_path, **machine), []
    monkeypatch.setattr(gpu, "start", lambda *, stage: driver.start(stage))
    monkeypatch.setattr(backend_bm, "SECRETS", tmp_path)
    monkeypatch.setattr(backend_bm, "load_verified", lambda: _launch(1124, 200))
    monkeypatch.setattr(boot, "startup_status", steps.append)
    assert gpu.main(["start"]) == 0
    assert gpu_launch.start_failure(tmp_path) == code
    # The console names the step, each of them a name that it lets through; the journal has the reason.
    assert steps[-1] == step and set(steps) <= boot._STARTUP_STAGES
    assert f"owner-vm gpu: {step}: " in capsys.readouterr().err


def test_a_launch_that_cannot_be_read_is_not_a_missing_gpu(tmp_path, monkeypatch, capsys):
    def unreadable():
        raise ValueError("no verified launch")

    monkeypatch.setattr(backend_bm, "SECRETS", tmp_path)
    monkeypatch.setattr(backend_bm, "load_verified", unreadable)
    assert gpu.main(["start"]) == 0
    assert gpu_launch.start_failure(tmp_path) == "gpu_registration_failed"
    assert "owner-vm gpu: gpu.launch: no verified launch" in capsys.readouterr().err


def test_checks_without_an_end_are_ended(tmp_path, monkeypatch):
    def hang(*, stage):
        stage("gpu.nvswitch")
        for _ in range(3):  # a poll that takes every error for "not yet"
            try:
                time.sleep(10)
            except Exception:  # noqa: BLE001
                continue

    monkeypatch.setattr(gpu, "checks_limit", lambda _verified, *, uptime: 1)
    monkeypatch.setattr(backend_bm, "load_verified", lambda: {"claims": {}})
    monkeypatch.setattr(gpu, "start", hang)
    monkeypatch.setattr(backend_bm, "SECRETS", tmp_path)
    started = time.monotonic()
    assert gpu.main(["start"]) == 0 and time.monotonic() - started < 8
    assert gpu_launch.start_failure(tmp_path) == "gpu_links_down"
    assert gpu.CHECKS_TIMEOUT_S < 1500  # the unit's own limit
    assert "TimeoutStartSec=1500\n" in (ROLE / "files/owner-vm-gpu.service").read_text()


def test_no_result_is_no_success(tmp_path):
    assert gpu.main([]) == 2
    with pytest.raises(OSError):
        gpu_launch.start_failure(tmp_path)
    for text in ("{}", '{"failure": "other"}', '{"failure": null, "more": 1}'):
        (tmp_path / gpu_launch.RESULT).write_text(text)
        with pytest.raises(ValueError):
            gpu_launch.start_failure(tmp_path)
    gpu_launch.record_result(tmp_path, None)
    assert gpu_launch.start_failure(tmp_path) is None


def _unit(text):
    """``{key: [values]}`` of a unit text (sections are irrelevant to the checks)."""
    fields: dict = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and not line.startswith("#"):
            fields.setdefault(key, []).append(value)
    return fields


@pytest.mark.parametrize("text", [gpu.PERSISTENCED_TEXT, gpu.FABRIC_TEXT])
def test_the_daemons_cross_the_soft_reboot_and_only_that(text):
    """systemd-soft-reboot.service(8), "Survive": no default dependencies, the survival setting and an explicit
    stop for the targets that really end the machine."""
    fields = _unit(text)
    assert fields["DefaultDependencies"] == ["no"]
    assert fields["SurviveFinalKillSignal"] == ["yes"]
    assert fields["IgnoreOnIsolate"] == ["yes"]
    for key in ("Conflicts", "Before"):
        (targets,) = fields[key]
        assert targets.split() == [
            "reboot.target",
            "kexec.target",
            "poweroff.target",
            "halt.target",
        ]
    # No sandbox setting: a mount namespace of its own would keep the stage-0 root busy.
    assert not [key for key in fields if key.startswith(("Private", "Protect", "Root"))]


def test_the_units_are_written_into_the_shared_run(tmp_path):
    units = tmp_path / "system"
    gpu.write_units(units, fabric=True)
    gpu.write_units(units, fabric=True)  # again: the same files
    wanted = units / "sysinit.target.wants" / gpu.SETUP_UNIT
    assert wanted.resolve() == units / gpu.SETUP_UNIT
    for name in gpu.MASKED_OWNER_UNITS:
        assert (units / name).readlink().as_posix() == "/dev/null"
    # The setup is for the owner OS: stage 0's own settings file stops it there.
    assert "ConditionPathExists=!/etc/chutes-owner-vm/stage0.json" in gpu.SETUP_TEXT
    # A GPU in trouble or a full disk never keeps the owner's system from starting.
    setup = _unit(gpu.SETUP_TEXT)
    assert setup["TimeoutStartSec"] == ["120"]
    assert all(command.startswith("-") for command in setup["ExecStart"])
    # The tree's mount has no default dependency, so a soft-reboot of the owner's unmounts it never.
    name = subprocess.run(  # nosec B603 B607 - fixed argv
        ["systemd-escape", "--path", "--suffix=mount", str(gpu.TREE)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    drop_in = units / f"{name}.d/10-chutes.conf"
    assert _unit(drop_in.read_text()) == {"DefaultDependencies": ["no"]}
    # Never beside systemd's own ldconfig.service: both write one cache file.
    assert "After=local-fs.target ldconfig.service" in gpu.SETUP_TEXT
    analyzed = subprocess.run(  # nosec B603 B607 - fixed argv
        ["systemd-analyze", "verify", "--man=no", *(str(units / name) for name in (gpu.PERSISTENCED_UNIT, gpu.FABRIC_UNIT))],
        capture_output=True,
        text=True,
    )
    unknown = [line for line in analyzed.stderr.splitlines() if "Unknown key" in line]
    # systemd before 255 has no soft-reboot survival; nothing else may be unknown.
    assert all("SurviveFinalKillSignal" in line for line in unknown), unknown


# lvm2's own units: Ubuntu 24.04 has no start command, Debian 13 has one.
@pytest.mark.parametrize("start", ["", "ExecStart=/bin/true\n"])
def test_lvm2_leaves_the_drivers_mount_alone_at_a_soft_reboot(tmp_path, start):
    """``blkdeactivate -u`` unmounts every device-mapper mount, and the driver's comes from the verity device."""
    units = tmp_path / "system"
    gpu.write_units(units)
    unit = units / "blk-availability.service"
    unit.write_text(
        "[Unit]\nDefaultDependencies=no\nConflicts=shutdown.target\n[Service]\nType=oneshot\nRemainAfterExit=yes\n"
        f"{start}ExecStop=/usr/sbin/blkdeactivate -u -l wholevg -m disablequeueing -r wait\n"
    )
    drop_in = units / "blk-availability.service.d/10-chutes.conf"
    # The empty value clears the unit's own command.
    assert _unit(drop_in.read_text()) == {"ExecStop": ["", "/bin/true"]}
    # A service without any command would not load, and the owner would see a broken unit.
    argv = ["systemd-analyze", "verify", "--man=no", str(unit)]
    assert "Refusing" not in subprocess.run(argv, capture_output=True, text=True).stderr  # nosec B603 - fixed argv
    if not start:
        drop_in.write_text("[Service]\nExecStop=\n")
        assert "Refusing" in subprocess.run(argv, capture_output=True, text=True).stderr  # nosec B603 - fixed argv


@pytest.mark.asyncio
async def test_the_owner_root_gets_the_driver_read_only_from_the_verity_tree(
    tmp_path, runner, chowns
):
    root = owner_root(tmp_path)
    lower = tmp_path / "lower"
    (lower / "usr/lib/chutes-nvidia").mkdir(parents=True)
    await gpu.hand_over(root, runner, lower=lower)
    ((mount, _),) = runner.calls  # and no program of the driver: the GPUs are ready since the registration
    assert mount[:5] == [
        "mount",
        "--bind",
        "-o",
        "ro",
        str(lower / "usr/lib/chutes-nvidia"),
    ]
    assert mount[5].startswith("/proc/self/fd/")
    assert (root / "usr/lib/chutes-nvidia").is_dir()
    assert (
        (root / "etc/ld.so.conf.d/00-chutes-nvidia.conf")
        .read_text()
        .endswith("\n/usr/lib/chutes-nvidia/usr/lib/x86_64-linux-gnu\n")
    )
    link = root / "usr/local/bin/nvidia-smi"
    assert link.readlink().as_posix() == "/usr/lib/chutes-nvidia/usr/bin/nvidia-smi"


@pytest.mark.asyncio
async def test_the_owners_own_nvidia_smi_link_is_kept(tmp_path, runner, chowns):
    root = owner_root(tmp_path)
    (tmp_path / "lower/usr/lib/chutes-nvidia").mkdir(parents=True)
    (root / "usr/local/bin").mkdir(parents=True)
    (root / "usr/local/bin/nvidia-smi").write_text("the owner's")
    await gpu.hand_over(root, runner, lower=tmp_path / "lower")
    assert (root / "usr/local/bin/nvidia-smi").read_text() == "the owner's"


@pytest.mark.asyncio
@pytest.mark.parametrize("trouble", ["full disk", "symlink in the way"])
async def test_a_root_that_takes_no_edit_still_starts(
    tmp_path, runner, chowns, monkeypatch, capsys, trouble
):
    """The edits run at every start: a customer whose disk is full must still get in to clean it up."""
    root = owner_root(tmp_path)
    (tmp_path / "lower/usr/lib/chutes-nvidia").mkdir(parents=True)
    if trouble == "full disk":

        def full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(gpu.Root, "write", full)
    else:
        (root / "etc/ld.so.conf.d").symlink_to("/elsewhere")
    await gpu.hand_over(root, runner, lower=tmp_path / "lower")
    assert [argv[0] for argv, _ in runner.calls] == ["mount"]
    assert "keeps its own setup" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_a_second_start_writes_nothing(tmp_path, runner, chowns, monkeypatch):
    root = owner_root(tmp_path)
    (tmp_path / "lower/usr/lib/chutes-nvidia").mkdir(parents=True)
    await gpu.hand_over(root, runner, lower=tmp_path / "lower")
    for name in ("write", "symlink"):
        monkeypatch.setattr(gpu.Root, name, lambda *_a, **_k: pytest.fail("a write"))
    await gpu.hand_over(root, runner, lower=tmp_path / "lower")


@pytest.mark.asyncio
async def test_a_vm_without_gpus_hands_over_as_before(tmp_path, runner, chowns):
    root = owner_root(tmp_path)
    await gpu.hand_over(
        root, runner, tree=tmp_path / "absent", lower=tmp_path / "lower"
    )
    assert runner.calls == []
    assert not (root / "etc/ld.so.conf.d").exists()


@pytest.mark.asyncio
async def test_the_handover_binds_the_driver_after_the_modules(
    tmp_path, runner, monkeypatch, chowns
):
    root = owner_root(tmp_path)
    lower = tmp_path / "lower"
    (lower / "usr/lib/modules/r").mkdir(parents=True)
    (lower / "usr/lib/chutes-nvidia").mkdir(parents=True)
    monkeypatch.setattr(handover, "write_login_keys", lambda *_: None)
    await handover.prepare_root(
        root_device="/dev/mapper/owner-root",
        authorized_keys={},
        write_netplan=lambda: None,
        run_command=runner,
        nextroot=root,
        release="r",
        lower=lower,
    )
    sources = [argv[4] for argv, _ in runner.calls if "--bind" in argv]
    assert sources == [
        str(lower / "usr/lib/modules/r"),
        str(lower / "usr/lib/chutes-nvidia"),
    ]


# --- the build role ---------------------------------------------------------------------------------


def _defaults():
    return yaml.safe_load((ROLE / "defaults/main.yml").read_text())


def test_the_kernel_and_its_driver_release_are_pinned_together():
    """The signed modules' package names the kernel of the owner images, and every NVIDIA package is of the one
    release of that branch."""
    defaults = _defaults()
    version = defaults["owner_vm_stage0_gpu_driver_version"]
    packages = {
        item["name"]: item for item in defaults["owner_vm_stage0_gpu_packages"]
    }
    toolkit = packages.pop("nvidia-container-toolkit-base")
    for name, item in packages.items():
        assert item["file"] == f"{name}_{version}-1ubuntu1_amd64.deb"
    for item in (*packages.values(), toolkit):
        assert re.fullmatch("[0-9a-f]{64}", item["sha256"])
    modules = defaults["owner_vm_stage0_gpu_modules"]
    kernel = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())["native_kernel_packages"]
    assert modules["kernel_release"] == kernel["release"]
    # Modules that Ubuntu built again for the same kernel, from a later driver release, have +1, +2, ... in their version.
    prefix = f"linux-restricted-signatures/linux-modules-nvidia-{version.split('.')[0]}-server-open-"
    package = re.fullmatch(
        re.escape(f"{prefix}{kernel['release']}_{kernel['version']}") + r"(\+[1-9][0-9]*)?_amd64\.deb", modules["path"]
    )
    assert package
    # One signed snapshot for the kernel and its modules; only modules built again may come from a later one.
    snapshot = re.compile(r"https://snapshot\.ubuntu\.com/ubuntu/([0-9]{8}T000000Z)/pool/(main|restricted)/l")
    modules_day = snapshot.fullmatch(modules["package_base_url"])[1]
    kernel_day = snapshot.fullmatch(kernel["package_base_url"])[1]
    assert modules_day == kernel_day or (package[1] and modules_day > kernel_day)


def test_every_download_is_checked_against_its_pinned_digest():
    tasks = yaml.safe_load((ROLE / "tasks/main.yml").read_text())
    downloads = [
        task["ansible.builtin.get_url"]
        for task in tasks
        if "ansible.builtin.get_url" in task
    ]
    assert [item["checksum"] for item in downloads] == [
        "sha256:{{ item.sha256 }}",
        "sha256:{{ owner_vm_stage0_gpu_modules.sha256 }}",
    ]
    # Nothing of NVIDIA's is installed as a package: no maintainer script, unit or DKMS build.
    installed = [
        task["ansible.builtin.apt"]["name"]
        for task in tasks
        if "ansible.builtin.apt" in task
    ]
    assert installed == ["libtirpc3t64"]


def test_library_names_without_a_version_lead_to_the_tree():
    """A program that asks for ``libnvidia-ml.so`` would otherwise get another driver release's from the image."""
    links = _defaults()["owner_vm_stage0_gpu_links"]
    assert "libnvidia-ml.so.1" in links
    assert all(re.fullmatch(r"libnvidia-[a-z0-9]+\.so\.[0-9]+", name) for name in links)
    (task,) = [
        task["ansible.builtin.file"]
        for task in yaml.safe_load((ROLE / "tasks/main.yml").read_text())
        if task.get("loop") == "{{ owner_vm_stage0_gpu_links }}"
    ]
    assert task["state"] == "link" and not task.get("force")


def test_the_tree_is_one_path_in_the_role_and_the_service():
    assert _defaults()["owner_vm_stage0_gpu_tree"] == str(gpu.TREE)
    text = (ROLE / "files/chutes-owner-vm-gpu-modprobe.conf").read_text()
    for module in gpu.MODULES:
        assert f"blacklist {module.replace('-', '_')}\n" in text


def test_stage0_waits_for_the_driver_and_the_allowlist_names_its_unit():
    drop_in = (ROLE / "files/20-owner-vm-gpu.conf").read_text()
    assert "Requires=owner-vm-gpu.service" in drop_in
    assert "After=owner-vm-gpu.service" in drop_in
    unit = (ROLE / "files/owner-vm-gpu.service").read_text()
    assert "chutes_owner_vm_stage0.gpu start" in unit
    assert "FailureAction=reboot-force" in unit
    assert "After=" in unit and "owner-vm-boot-gate.service" in unit
    tasks = (ROLES / "owner-vm-stage0/tasks/main.yml").read_text()
    assert tasks.count("(['owner-vm-gpu.service'] if (owner_vm_stage0_gpu |") == 2


def test_the_driver_role_runs_before_the_deny_by_default_pass():
    plays = yaml.safe_load(
        (REPO_ROOT / "ansible/guest/playbooks/owner-vm-stage0.yml").read_text()
    )
    roles = [
        (task["ansible.builtin.include_role"]["name"], task.get("when"))
        for play in plays
        for task in play["tasks"]
        if "ansible.builtin.include_role" in task
    ]
    names = [name for name, _ in roles]
    assert names.index("owner-vm-stage0-gpu") < names.index("owner-vm-stage0")
    assert ("owner-vm-stage0-gpu", "owner_vm_stage0_gpu | bool") in roles
