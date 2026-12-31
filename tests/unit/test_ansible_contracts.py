import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
GPU_TASKS = ROOT / "ansible/guest/roles/gpu/tasks/device-setup.yml"
GPU_DEFAULTS = ROOT / "ansible/guest/roles/gpu/defaults/main.yml"
GPU_PACKAGE_VERIFY = ROOT / "ansible/guest/roles/gpu/tasks/verify-package-matrix.yml"
DISABLE_CONSOLE_TASKS = ROOT / "ansible/guest/roles/disable-console/tasks/main.yml"
ACPI_DIAGNOSTIC = ROOT / "guest-tools/scripts/extract-acpi.sh"
GUEST_GROUP_VARS = ROOT / "ansible/guest/playbooks/group_vars/all.yml"
COMMON_SYSTEM_TASKS = ROOT / "ansible/guest/roles/common/tasks/system.yml"
GPU_PLAYBOOK = ROOT / "ansible/guest/playbooks/gpu-tee-vm.yml"
NVIDIA_REQUIRED_PACKAGES = (
    "libnvidia-cfg1",
    "libnvidia-common",
    "libnvidia-compute",
    "libnvidia-decode",
    "libnvidia-encode",
    "libnvidia-extra",
    "libnvidia-fbc1",
    "libnvidia-gl",
    "libnvidia-gpucomp",
    "libnvidia-nscq",
    "nvidia-dkms-open",
    "nvidia-fabricmanager",
    "nvidia-firmware",
    "nvidia-imex",
    "nvidia-kernel-common",
    "nvidia-kernel-source-open",
    "nvidia-modprobe",
    "nvidia-persistenced",
    "nvidia-settings",
)
NVIDIA_CONTAINER_REQUIRED_PACKAGES = (
    "libnvidia-container-tools",
    "libnvidia-container1",
    "nvidia-container-toolkit",
    "nvidia-container-toolkit-base",
)


def test_gpu_artifact_gate_has_exactly_four_required_assertions():
    playbook = yaml.safe_load(GPU_PLAYBOOK.read_text(encoding="utf-8"))
    assertions = playbook[0]["tasks"][0]["ansible.builtin.assert"]["that"]

    assert assertions == [
        "gpu_artifact | default(false) | bool",
        "no_cache == 'true'",
        "gpu_build_binding_sha256 is match('^[0-9a-f]{64}\\Z')",
        # TDX or bare-metal SEV-SNP (inventory.snp-vms-gpu.yml).
        "(tee_type | default('')) in ['tdx', 'sev-snp']",
    ]

    run_vm = yaml.safe_load(
        (ROOT / "ansible/guest/roles/run-vm/tasks/main.yml").read_text(encoding="utf-8")
    )
    clean_build = next(
        task
        for task in run_vm
        if task["name"] == "Require a clean manifest-bound GPU build"
    )
    assert clean_build["ansible.builtin.assert"]["that"] == [
        "no_cache == 'true'",
        "gpu_build_binding_sha256 is match('^[0-9a-f]{64}\\Z')",
    ]
    pattern = r"^[0-9a-f]{64}\Z"
    assert re.match(pattern, "a" * 64)
    assert re.match(pattern, "a" * 64 + "\n") is None
    assert re.match(pattern, "A" * 64) is None


def test_the_tdx_gpu_image_runs_official_chutes_for_the_production_validator_only():
    def inventory(name):
        document = yaml.safe_load((ROOT / f"ansible/guest/inventory.{name}.yml").read_text())
        return document["all"]["vars"]

    gpu = inventory("tdx-vms-gpu")
    named = gpu["chutes_prod_compat_validator_ss58s"]
    assert named == inventory("cpu")["validator"] != gpu["validator"]
    assert "chutes_prod_compat_validator_ss58s" not in inventory("snp-vms-gpu")


def test_the_prod_compat_api_is_a_setting_that_production_leaves_alone():
    """Only a test installation of the API names its own address, and then with its validator and its hosts."""

    role = ROOT / "ansible/guest/roles/chutes-agent"
    names = ("chutes_prod_compat_api_url", "chutes_prod_compat_egress_hosts")
    defaults = yaml.safe_load((role / "defaults/main.yml").read_text())
    assert [defaults[name] for name in names] == ["", ""]
    for path in (ROOT / "ansible/guest").glob("inventory*.yml"):
        assert not any(name in path.read_text() for name in names), path
    tasks = {
        task["name"]: task for task in yaml.safe_load((role / "tasks/main.yml").read_text())
    }
    checked = tasks["Require the prod-compat API and its hosts together"]
    assert len(checked["ansible.builtin.assert"]["that"]) == 3
    written = tasks["Name the prod-compat API and its hosts in the measured agent env"]
    env = (role / "files/agent.env").read_text()
    for item in written["loop"]:
        assert env.count(f"\n{item['name']}=") == 1


def test_gpu_playbook_is_platform_only_with_measured_miner_absence():
    playbook = yaml.safe_load(GPU_PLAYBOOK.read_text(encoding="utf-8"))
    inventory = (ROOT / "ansible/guest/inventory.tdx-vms-gpu.yml").read_text()
    roles = [
        task["ansible.builtin.include_role"]["name"]
        for play in playbook
        for task in play.get("tasks", [])
        if isinstance(task, dict) and "ansible.builtin.include_role" in task
    ]

    # The miner-mode stack is never included as a full role.
    assert "k3s" not in roles
    assert "chutes-gpu" not in roles
    assert "system-manager" not in roles
    assert "chutes-agent" in roles
    assert "gpu-artifact" in roles
    assert "rtmr3-measure" in roles
    scoped = [
        (
            task["ansible.builtin.include_role"]["name"],
            task["ansible.builtin.include_role"].get("tasks_from"),
        )
        for play in playbook
        for task in play.get("tasks", [])
        if isinstance(task, dict) and "ansible.builtin.include_role" in task
        if task["ansible.builtin.include_role"].get("tasks_from")
    ]
    # And the development-only keyed checkpoint's task files, each under the checkpoint
    # mode's condition.
    assert scoped == [
        ("build-checkpoint", "gate-extra-vars.yml"),
        ("build-checkpoint", "guest-scope.yml"),
        ("build-checkpoint", "enabled-units-start.yml"),
        ("guest-services", "install-guest-pinned-runtime.yml"),
        ("guest-services", "install-nvevidence-pinned-runtime.yml"),
        ("cosign", "install-cosign.yml"),
        ("chutes-provision", "wireguard.yml"),
        ("chutes-agent", "firewall-dependency.yml"),
        ("chutes-agent", "container-runtime.yml"),
        ("build-checkpoint", "cut.yml"),
        ("build-checkpoint", "boot-report.yml"),
        ("build-checkpoint", "unmask.yml"),
        ("cosign", "install-cosign"),
        ("cleanup-orchestration", "cleanup-attestation-service"),
        ("build-checkpoint", "inrelease.yml"),
        ("gpu", "verify-package-matrix"),
        ("build-checkpoint", "record-gpu.yml"),
    ]
    rtmr_play = next(
        play
        for play in playbook
        if play["name"] == "Install deterministic platform-only runtime RTMR3"
    )
    assert rtmr_play["tasks"][0]["vars"] == {
        "rtmr3_runtime_service": True,
        "rtmr3_gpu_platform_only": True,
    }
    assert "rtmr3_gpu_platform_only: true" in inventory
    assert "rtmr3_gpu_dual_mode" not in inventory


def test_guest_native_kernel_is_the_exact_image_and_headers_of_every_class():
    """The shared defaults pin the native kernel exactly, the native install names it with
    no class condition, and no HWE task or variable exists."""

    variables = yaml.safe_load(GUEST_GROUP_VARS.read_text())
    variables_text = GUEST_GROUP_VARS.read_text()
    tasks_text = COMMON_SYSTEM_TASKS.read_text()

    assert variables["guest_native_kernel_version"] == "7.0.0-56.56"
    assert variables["guest_native_kernel_release"] == "7.0.0-56-generic"
    (install,) = [
        task
        for task in yaml.safe_load(tasks_text)
        if task.get("name") == "Install the pinned native guest kernel and headers"
    ]
    assert install["ansible.builtin.apt"]["name"] == [
        "linux-image-{{ guest_native_kernel_release }}={{ guest_native_kernel_version }}",
        "linux-headers-{{ guest_native_kernel_release }}={{ guest_native_kernel_version }}",
    ]
    assert "when" not in install
    for text in (variables_text, tasks_text):
        assert "guest_hwe_kernel_version" not in text
        assert "hwe" not in text.lower()


def test_gpu_role_initializes_then_validates_docker_config_without_discarding_it():
    source = GPU_TASKS.read_text()

    initialize = source.index(
        "- name: Initialize an absent or empty Docker daemon configuration"
    )
    validate = source.index(
        "- name: Validate the Docker daemon configuration before nvidia-ctk"
    )
    configure = source.index("- name: Configure NVIDIA Container Toolkit for Docker")

    assert initialize < validate < configure
    assert "python3 -m json.tool /etc/docker/daemon.json" in source
    assert "printf '{}" not in source
    assert "TODO" not in source


def test_gpu_role_always_converges_and_verifies_complete_pinned_package_matrix():
    source = GPU_TASKS.read_text()
    defaults = yaml.safe_load(GPU_DEFAULTS.read_text())
    convergence_start = source.index("- name: NVIDIA Package Convergence")
    block_start = source.index("      block:", convergence_start)
    convergence_header = source[convergence_start:block_start]
    matrix_download = source.index(
        "- name: Download exact NVIDIA driver package closure",
        block_start,
    )
    matrix_install = source.index(
        "- name: Install exact NVIDIA driver package closure",
        matrix_download,
    )
    matrix_read = source.index(
        "- name: Read installed NVIDIA package matrix", matrix_install
    )
    matrix_verify = source.index(
        "- name: Verify complete NVIDIA package matrix", matrix_read
    )
    support_matrix_read = source.index(
        "- name: Read installed NVIDIA driver support package matrix", matrix_verify
    )
    support_matrix_verify = source.index(
        "- name: Verify complete NVIDIA driver support package matrix",
        support_matrix_read,
    )
    matrix_cleanup = source.index(
        "- name: Remove NVIDIA driver package archives", support_matrix_verify
    )
    retention = source.index(
        "- name: Retain the measured NVIDIA package closure through image cleanup",
        matrix_cleanup,
    )
    dkms_verify = source.index(
        "- name: Read the kernels DKMS built the driver for"
    )
    setup_start = source.index("- name: GPU Setup Tasks", dkms_verify)
    setup_block = source.index("      block:", setup_start)
    setup_header = source[setup_start:setup_block]

    assert "target_driver_installed.stdout" not in convergence_header
    assert "target_driver_installed.stdout == 'missing'" in setup_header
    download_scope = source[matrix_download:matrix_install]
    assert 'checksum: "sha256:{{ item.sha256 }}"' in download_scope
    assert "nvidia_locked_packages" in download_scope
    install_scope = source[matrix_install:matrix_read]
    assert "'apt-get'" in install_scope
    assert "'--allow-downgrades'" in install_scope
    assert "'--no-install-recommends'" in install_scope
    assert (
        matrix_download
        < matrix_install
        < matrix_read
        < matrix_verify
        < support_matrix_read
        < support_matrix_verify
        < matrix_cleanup
        < retention
        < dkms_verify
    )
    retention_scope = source[retention:dkms_verify]
    assert "['apt-mark', 'manual']" in retention_scope
    assert "+ gpu_required_driver_packages" in retention_scope
    assert "gpu_required_driver_support_packages" in retention_scope
    assert "map(attribute='name')" in retention_scope
    assert "+ gpu_required_container_packages" in retention_scope
    assert tuple(defaults["gpu_required_driver_packages"]) == NVIDIA_REQUIRED_PACKAGES
    assert (
        tuple(defaults["gpu_required_container_packages"])
        == NVIDIA_CONTAINER_REQUIRED_PACKAGES
    )
    # The support packages (the four EGL bridges, dkms, libxnvctrl0) are the current lock's
    # (gpu-1.15.0.json) ubuntu2604 entries, each at its exact version, file name and digest.
    assert (
        tuple(
            (item["name"], item["version"])
            for item in defaults["gpu_required_driver_support_packages"]
        )
        == LIVE_SUPPORT_PACKAGES
    )
    assert '"libnvidia-nscq={{ nvidia_pkg_version }}"' in convergence_header
    for package in NVIDIA_REQUIRED_PACKAGES:
        assert f'"{package}={{{{ nvidia_pkg_version }}}}"' in convergence_header
    live = _live_nvidia_lock_entries()
    for name, version in LIVE_SUPPORT_PACKAGES:
        entry = live[f"nvidia-driver-{name}"]
        assert entry["url"].startswith(f"{LIVE_NVIDIA_BASE_URL}/")
        filename = entry["url"].removeprefix(f"{LIVE_NVIDIA_BASE_URL}/")
        assert (
            f'{{name: {name}, filename: "{filename}", sha256: "{entry["sha256"]}"}}'
            in convergence_header
        )
        assert name in GPU_DEFAULTS.read_text()
        assert version in GPU_DEFAULTS.read_text()


LIVE_NVIDIA_BASE_URL = (
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64"
)
LIVE_SUPPORT_PACKAGES = (
    ("libnvidia-egl-gbm1", "1.1.3-1ubuntu1"),
    ("libnvidia-egl-wayland21", "1.0.1-1ubuntu1"),
    ("libnvidia-egl-xcb1", "1.0.5-1ubuntu1"),
    ("libnvidia-egl-xlib1", "1.0.5-1ubuntu1"),
    ("dkms", "1:3.4.3-1ubuntu1"),
    ("libxnvctrl0", "595.112.13-1ubuntu1"),
)


def _live_nvidia_lock_entries() -> dict:
    build_inputs = json.loads(
        (ROOT / "guest-tools/build-inputs/gpu-1.15.0.json").read_text()
    )
    return {item["name"]: item for item in build_inputs["inputs"]}


def test_gpu_post_cleanup_gate_rechecks_the_complete_pinned_package_matrix():
    tasks = yaml.safe_load(GPU_PACKAGE_VERIFY.read_text())

    assert [task["name"] for task in tasks] == [
        "Read retained NVIDIA driver package matrix",
        "Verify retained NVIDIA driver package matrix",
        "Read retained NVIDIA driver support package matrix",
        "Verify retained NVIDIA driver support package matrix",
        "Read retained NVIDIA Container Toolkit package matrix",
        "Verify retained NVIDIA Container Toolkit package matrix",
        "Read the retained model image tools",
        "Verify the retained model image tools",
        "Read the class kernel's model image modules",
        "Verify the class kernel has the model image modules",
    ]
    assert tasks[0]["loop"] == "{{ gpu_required_driver_packages }}"
    assert tasks[1]["ansible.builtin.assert"]["that"] == [
        'item.stdout == "install ok installed|" ~ nvidia_pkg_version'
    ]
    assert tasks[2]["loop"] == "{{ gpu_required_driver_support_packages }}"
    assert tasks[3]["ansible.builtin.assert"]["that"] == [
        'item.stdout == "install ok installed|" ~ item.item.version'
    ]
    assert tasks[4]["loop"] == "{{ gpu_required_container_packages }}"
    assert tasks[5]["ansible.builtin.assert"]["that"] == [
        'item.stdout == "install ok installed|" ~ nvidia_container_toolkit_version'
    ]
    # The agent's model image tools and the class kernel's erofs and dm_verity modules.
    assert tasks[6]["loop"] == "{{ gpu_model_image_packages }}"
    assert tasks[7]["ansible.builtin.assert"]["that"] == [
        "item.rc == 0",
        'item.stdout == "install ok installed"',
    ]
    assert tasks[8]["ansible.builtin.command"]["argv"][:3] == ["modinfo", "-k", "{{ guest_native_kernel_release | default(ansible_kernel) }}"]
    assert tasks[8]["loop"] == "{{ gpu_model_image_kernel_modules }}"
    assert tasks[9]["ansible.builtin.assert"]["that"] == [
        "item.rc == 0",
        "item.stdout | trim | length > 0",
    ]


def test_every_gpu_image_installs_and_keeps_the_model_image_tools():
    defaults = yaml.safe_load(GPU_DEFAULTS.read_text())
    assert defaults["gpu_model_image_packages"] == ["erofs-utils", "cryptsetup-bin"]
    assert defaults["gpu_model_image_kernel_modules"] == ["erofs", "dm_verity"]
    (block,) = [task for task in yaml.safe_load(GPU_TASKS.read_text()) if task["name"] == "Check CUDA"]
    assert "when" not in block  # every GPU build, the per-workload artifact included
    by_name = {task["name"]: task for task in block["block"]}
    install = by_name["Install the model image tools (mkfs.erofs, veritysetup)"]
    assert install["ansible.builtin.apt"]["name"] == "{{ gpu_model_image_packages }}"
    assert "when" not in install
    keep = by_name["Keep the model image tools through cleanup's autoremove"]
    assert keep["ansible.builtin.command"]["argv"] == "{{ ['apt-mark', 'manual'] + gpu_model_image_packages }}"


def test_gpu_lockdown_preserves_the_libx11_runtime_dependency():
    tasks = yaml.safe_load(DISABLE_CONSOLE_TASKS.read_text())
    legacy_removal = next(
        task
        for task in tasks
        if task["name"] == "Remove legacy remote access and unnecessary packages"
    )
    x11_removal = next(
        task
        for task in tasks
        if task["name"]
        == "Remove X11 runtime data from images without a measured GPU GL closure"
    )

    assert "libx11-data" not in legacy_removal["ansible.builtin.package"]["name"]
    assert x11_removal["ansible.builtin.package"] == {
        "name": "libx11-data",
        "state": "absent",
    }
    assert x11_removal["when"] == "not (gpu_artifact | default(false) | bool)"


def test_acpi_script_refuses_implicit_production_measurement_use():
    env = os.environ.copy()
    env.pop("CHUTES_ALLOW_NON_PRODUCTION_ACPI_DUMP", None)

    result = subprocess.run(
        ["bash", str(ACPI_DIAGNOSTIC)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "does not reproduce the production chutes.guest topology" in result.stderr
    assert "cannot produce or validate a TDX launch measurement" in result.stderr


def test_acpi_script_writes_only_to_a_diagnostic_path():
    source = ACPI_DIAGNOSTIC.read_text()

    assert 'OUT_DIR="${OUT_DIR:-diagnostics/acpi}"' in source
    assert "measure/acpi" not in source
    assert "same QEMU topology as the real" not in source


def test_every_image_refuses_the_sctp_and_smc_modules():
    """The two protocols and their socket-diagnosis modules are refused by name and by alias, on
    every image class; the file is a measured modprobe.d file."""
    role = ROOT / "ansible/guest/roles/security"
    tasks = yaml.safe_load(
        (role / "tasks/boot-hardening.yml").read_text(encoding="utf-8")
    )
    refusal = next(
        task
        for task in tasks
        if task["name"] == "Refuse the SCTP and SMC protocol modules"
    )
    copy = refusal["ansible.builtin.copy"]
    assert copy["dest"] == "/etc/modprobe.d/chutes-no-sctp-smc.conf"
    assert copy["mode"] == "0644"
    assert "when" not in refusal
    directives = [
        line
        for line in (role / "files" / copy["src"]).read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert directives == [
        directive
        for module in ("sctp", "sctp_diag", "smc", "smc_diag")
        for directive in (f"install {module} /bin/false", f"blacklist {module}")
    ]


def test_every_image_refuses_the_vm_generation_id_driver():
    role = ROOT / "ansible/guest/roles/security"
    refusal = next(
        task
        for task in yaml.safe_load(
            (role / "tasks/boot-hardening.yml").read_text(encoding="utf-8")
        )
        if task["name"] == "Refuse the VM Generation ID driver"
    )
    copy = refusal["ansible.builtin.copy"]
    assert copy["dest"] == "/etc/modprobe.d/chutes-no-vmgenid.conf"
    assert copy["mode"] == "0644"
    assert "when" not in refusal
    assert [
        line
        for line in (role / "files" / copy["src"]).read_text().splitlines()
        if line and not line.startswith("#")
    ] == ["install vmgenid /bin/false", "blacklist vmgenid"]


def test_gpu_guest_blacklists_the_in_tree_gpu_drivers_that_race_the_nvidia_driver():
    """On kernel 7.0+ udev binds the in-tree nouveau (and nova_core / nvidiafb) to
    the passed-through GPU ahead of the NVIDIA driver, leaving it unbound; the
    nouveau probe of a CC-mode RTX PRO 6000 inside the guest can bring the whole host down.
    The blacklist is a measured modprobe.d file.
    """
    tasks = yaml.safe_load(GPU_TASKS.read_text(encoding="utf-8"))
    blacklist = next(
        task
        for task in tasks
        if task["name"] == "Blacklist in-tree GPU drivers that race the NVIDIA driver"
    )
    copy = blacklist["ansible.builtin.copy"]
    assert copy["dest"] == "/etc/modprobe.d/blacklist-gpu-guest.conf"
    assert copy["mode"] == "0644"
    directives = [
        line.strip()
        for line in copy["content"].splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert directives == [
        "blacklist nova_core",
        "blacklist nouveau",
        "blacklist nvidiafb",
        "options nouveau modeset=0",
    ]
    assert "when" not in blacklist
    # The blacklist precedes the nvidia-drm blacklist; both are unconditional.
    names = [task["name"] for task in tasks]
    assert names.index(blacklist["name"]) < names.index("Blacklist nvidia-drm module")


# nvidia-persistenced-config.service is an explicit, bounded NVIDIA readiness step. It does
# not wait for dev-nvidia0.device (no kernel device backs /dev/nvidia0, so systemd never sees it
# and the wait would always run into the 90 s default), and it has no Condition escape.
PERSISTENCED_CONFIG_UNIT = (
    ROOT / "ansible/guest/roles/gpu/files/nvidia-persistenced-config.service"
)
PERSISTENCED_CONFIG_SCRIPT = (
    ROOT / "ansible/guest/roles/gpu/files/nvidia-persistenced-config.sh"
)
PERSISTENCED_REQUIRE_CONFIG = (
    "[Unit]\n"
    "Requires=nvidia-persistenced-config.service\n"
    "After=nvidia-persistenced-config.service\n"
)


def _unit_entries(text: str) -> dict[str, list[tuple[str, str]]]:
    sections: dict[str, list[tuple[str, str]]] = {}
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current = stripped[1:-1]
            sections.setdefault(current, [])
            continue
        key, _, value = stripped.partition("=")
        assert current is not None, line
        sections[current].append((key, value))
    return sections


def _unit_words(sections, section: str, key: str) -> set[str]:
    return {
        word
        for name, value in sections.get(section, [])
        if name == key
        for word in value.split()
    }


def _flatten_tasks(tasks):
    for task in tasks:
        yield task
        for key in ("block", "rescue", "always"):
            yield from _flatten_tasks(task.get(key, []))


def test_persistenced_config_unit_orders_on_the_udev_replay_and_has_no_escape():
    text = PERSISTENCED_CONFIG_UNIT.read_text()
    sections = _unit_entries(text)
    assert set(sections) == {"Unit", "Service", "Install"}
    unit = sections["Unit"]
    # No passive device wait and no Condition/Assert skip path.
    assert "dev-nvidia0" not in "\n".join(f"{k}={v}" for k, v in unit)
    assert not [key for key, _ in unit if key.startswith(("Condition", "Assert"))]
    assert not [key for key, _ in unit if key in {"Wants", "Requires", "BindsTo"}]
    assert _unit_words(sections, "Unit", "After") == {
        "local-fs.target",
        "systemd-modules-load.service",
        "systemd-udev-trigger.service",
    }
    assert _unit_words(sections, "Unit", "Before") == {"nvidia-persistenced.service"}
    assert ("DefaultDependencies", "no") in unit
    assert ("RequiresMountsFor", "/tmp") in unit
    assert sections["Service"] == [
        ("Type", "oneshot"),
        ("RemainAfterExit", "yes"),
        ("ExecStart", "/usr/local/sbin/nvidia-persistenced-config.sh"),
        ("TimeoutStartSec", "90"),
    ]
    assert sections["Install"] == [("WantedBy", "multi-user.target")]
    # The unit's backstop exceeds the script's own two bounded waits (settle, then binding).
    script = PERSISTENCED_CONFIG_SCRIPT.read_text()
    timeout = re.search(r"^READY_TIMEOUT_SECONDS=(\d+)$", script, re.MULTILINE)
    assert timeout is not None and int(timeout.group(1)) == 30
    assert 2 * int(timeout.group(1)) < 90


def test_persistenced_requires_its_configuration_unit_from_the_build_on():
    tasks = list(_flatten_tasks(yaml.safe_load(GPU_TASKS.read_text())))
    names = [task.get("name") for task in tasks]
    setup = next(task for task in tasks if task.get("name") == "GPU Setup Tasks")
    in_setup = [task.get("name") for task in _flatten_tasks(setup["block"])]
    directory = next(
        task
        for task in tasks
        if task.get("name") == "Create the nvidia-persistenced drop-in directory"
    )
    dropin = next(
        task
        for task in tasks
        if task.get("name")
        == "Require the configuration service before nvidia-persistenced may start"
    )
    assert directory["ansible.builtin.file"] == {
        "path": "/etc/systemd/system/nvidia-persistenced.service.d",
        "state": "directory",
        "owner": "root",
        "group": "root",
        "mode": "0755",
    }
    assert dropin["ansible.builtin.copy"] == {
        "dest": "/etc/systemd/system/nvidia-persistenced.service.d/10-require-config.conf",
        "owner": "root",
        "group": "root",
        "mode": "0644",
        "content": PERSISTENCED_REQUIRE_CONFIG,
    }
    # Installed with the unit it names, before the reload and the daemon's enablement, and
    # with no condition of its own (the block's driver-install condition governs both).
    assert "when" not in directory and "when" not in dropin
    for name in (
        "Install nvidia-persistenced configuration service",
        directory["name"],
        dropin["name"],
        "Reload systemd after installing nvidia-persistenced config units",
        "Enable nvidia-persistenced for next boot",
    ):
        assert name in in_setup
    assert (
        names.index("Install nvidia-persistenced configuration service")
        < names.index(directory["name"])
        < names.index(dropin["name"])
        < names.index(
            "Reload systemd after installing nvidia-persistenced config units"
        )
        < names.index("Enable nvidia-persistenced for next boot")
    )
    # The boot-time override repeats the same two lines; the build-time drop-in is what holds
    # when the script fails before writing it.
    assert PERSISTENCED_REQUIRE_CONFIG in PERSISTENCED_CONFIG_SCRIPT.read_text()


def _persistenced_config_root(
    tmp_path,
    functions: dict[str, tuple[str, str]],
    bound: set[str],
    procfs: set[str],
    lspci: str = "",
    settle_rc: int = 0,
):
    """A fake sysfs/procfs and stub tools, and the shipped script rehomed onto them."""
    devices = tmp_path / "sys/bus/pci/devices"
    driver = tmp_path / "sys/bus/pci/drivers/nvidia"
    gpus = tmp_path / "proc/driver/nvidia/gpus"
    dropins = tmp_path / "etc/systemd/system/nvidia-persistenced.service.d"
    for path in (devices, driver, gpus):
        path.mkdir(parents=True)
    for bdf, (vendor, pci_class) in functions.items():
        (devices / bdf).mkdir()
        (devices / bdf / "vendor").write_text(vendor + "\n")
        (devices / bdf / "class").write_text(pci_class + "\n")
    for bdf in bound:
        (driver / bdf).symlink_to(devices / bdf)
    for bdf in procfs:
        (gpus / bdf).mkdir()
        (gpus / bdf / "information").write_text("Model: fixture\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.log"
    stubs = {
        "udevadm": f'echo "udevadm $*" >> "{log}"\nexit {settle_rc}\n',
        "lspci": f"printf '%s' '{lspci}'\n",
        "systemctl": f'echo "systemctl $*" >> "{log}"\n',
        "logger": "exit 0\n",
    }
    for name, body in stubs.items():
        stub = bin_dir / name
        stub.write_text("#!/bin/sh\n" + body)
        stub.chmod(0o755)
    text = PERSISTENCED_CONFIG_SCRIPT.read_text()
    for literal, replacement in {
        '"/sys/bus/pci/devices"': f'"{devices}"',
        '"/sys/bus/pci/drivers/nvidia"': f'"{driver}"',
        '"/proc/driver/nvidia/gpus"': f'"{gpus}"',
        '"/etc/systemd/system/nvidia-persistenced.service.d"': f'"{dropins}"',
        "READY_TIMEOUT_SECONDS=30": "READY_TIMEOUT_SECONDS=1",
    }.items():
        assert text.count(literal) == 1, literal
        text = text.replace(literal, replacement)
    script = tmp_path / "nvidia-persistenced-config.sh"
    script.write_text(text)
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    result = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        env={"PATH": f"{bin_dir}:/usr/bin:/bin", "TMPDIR": str(scratch)},
        timeout=60,
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return result, calls, dropins / "override.conf"


GPU_A = "0000:17:00.0"
GPU_B = "0000:3d:00.0"
NVSWITCH = "0000:05:00.0"
OTHER_VGA = "0000:00:02.0"
PCI_FIXTURE = {
    GPU_A: ("0x10de", "0x030200"),
    GPU_B: ("0x10de", "0x030000"),
    # Neither is a GPU the readiness step waits for: an NVSwitch bridge, a non-NVIDIA VGA.
    NVSWITCH: ("0x10de", "0x068000"),
    OTHER_VGA: ("0x1234", "0x030000"),
}


@pytest.mark.parametrize(
    "lspci, flag",
    [
        (
            "00:02.0 VGA compatible controller [0300]: fixture [1234:1111]\n",
            "--persistence-mode",
        ),
        (
            "05:00.0 Bridge [0680]: NVIDIA Corporation GH100 [H100 NVSwitch] [10de:22a3]\n",
            "--uvm-persistence-mode",
        ),
    ],
)
def test_persistenced_config_writes_the_override_once_every_gpu_is_bound(
    tmp_path, lspci, flag
):
    shipped = PERSISTENCED_CONFIG_SCRIPT.read_bytes()
    result, calls, override = _persistenced_config_root(
        tmp_path, PCI_FIXTURE, {GPU_A, GPU_B}, {GPU_A, GPU_B}, lspci=lspci
    )
    assert result.returncode == 0, result.stderr
    # The udev replay is drained first; the reload follows the written override.
    assert calls == ["udevadm settle --timeout=1", "systemctl daemon-reload"]
    assert override.read_text() == (
        PERSISTENCED_REQUIRE_CONFIG
        + "\n[Service]\nExecStart=\n"
        + f"ExecStart=/usr/bin/nvidia-persistenced {flag} --verbose\n"
        + "TimeoutStartSec=600\n"
    )
    assert f"NVIDIA driver bound to 2 GPU function(s): {GPU_A} {GPU_B}" in result.stdout
    assert PERSISTENCED_CONFIG_SCRIPT.read_bytes() == shipped


@pytest.mark.parametrize(
    "functions, bound, procfs, message",
    [
        # No NVIDIA GPU at all (only an NVSwitch bridge and another vendor's VGA).
        (
            {NVSWITCH: PCI_FIXTURE[NVSWITCH], OTHER_VGA: PCI_FIXTURE[OTHER_VGA]},
            set(),
            set(),
            "no NVIDIA GPU PCI function is present",
        ),
        # One of two GPUs never binds to the driver.
        (PCI_FIXTURE, {GPU_A}, {GPU_A}, f"NVIDIA GPU function(s) {GPU_B} not bound"),
        # Bound, but the driver never finished its probe (no procfs GPU entry).
        (
            PCI_FIXTURE,
            {GPU_A, GPU_B},
            {GPU_A},
            f"NVIDIA GPU function(s) {GPU_B} not bound",
        ),
        # Nothing bound (driver absent or every probe failed).
        (
            PCI_FIXTURE,
            set(),
            set(),
            f"NVIDIA GPU function(s) {GPU_A} {GPU_B} not bound",
        ),
    ],
)
def test_persistenced_config_fails_closed_without_a_bound_nvidia_gpu(
    tmp_path, functions, bound, procfs, message
):
    result, calls, override = _persistenced_config_root(
        tmp_path, functions, bound, procfs
    )
    assert result.returncode == 1
    assert message in result.stderr
    # Nothing is configured and systemd is not reloaded: nvidia-persistenced, which Requires=
    # this unit from the build on, never starts with the package defaults.
    assert calls == ["udevadm settle --timeout=1"]
    assert not override.parent.exists()


def test_persistenced_config_checks_the_binding_when_the_udev_settle_times_out(
    tmp_path,
):
    result, calls, override = _persistenced_config_root(
        tmp_path, PCI_FIXTURE, {GPU_A, GPU_B}, {GPU_A, GPU_B}, settle_rc=1
    )
    assert result.returncode == 0, result.stderr
    assert "udev queue not drained after 1 s" in result.stdout
    assert calls == ["udevadm settle --timeout=1", "systemctl daemon-reload"]
    assert "--persistence-mode --verbose" in override.read_text()
    unbound, _, missing = _persistenced_config_root(
        tmp_path / "unbound", PCI_FIXTURE, set(), set(), settle_rc=1
    )
    assert unbound.returncode == 1 and not missing.parent.exists()


def test_an_owner_build_describes_its_image_for_the_measurement():
    """The build's output names the image's TEE, guest integration and SSH."""
    plays = yaml.safe_load((ROOT / "ansible/guest/playbooks/cpu-tee-vm.yml").read_text())
    (task,) = [
        task
        for play in plays
        for task in play.get("tasks", [])
        if task.get("name") == "Describe the owner image for its measurement"
    ]
    assert task["when"] == "chutes_byovm | default(false) | bool"
    copy = task["ansible.builtin.copy"]
    assert copy["dest"].endswith(".owner-image.json")
    for field in ("schema", "compute_type", "tee_type", "guest_integration_version", "ssh"):
        assert f"'{field}'" in copy["content"]
