"""CPU release inputs override every play without moving the GPU baseline."""

import os
import shlex
import subprocess
from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"


def test_cpu_release_inputs_apply_to_controller_and_dynamic_guest():
    plays = yaml.safe_load((GUEST / "playbooks/cpu-tee-vm.yml").read_text())
    assert {play["hosts"] for play in plays} == {"host", "vm"}
    for play in plays:
        assert "../vars/cpu-release.yml" in play["vars_files"]
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
    assert release["ubuntu_version"] == "26.04"
    # The native kernel of every managed class but the sandbox one (tests/host/test_class_kernel_release_render.py renders it).
    assert release["guest_native_kernel_release"].endswith(" else '7.0.0-30-generic' }}")
    assert release["guest_native_kernel_version"].endswith(" else '7.0.0-30.30' }}")
    for variant in (
        "cpu",
        "storage",
        "snp",
        "storage-snp",
        "tdx-gcp",
        "snp-gcp",
    ):
        inventory = yaml.safe_load((GUEST / f"inventory.{variant}.yml").read_text())
        assert inventory["all"]["vars"]["apt_mirror"].endswith("/20260901T000000Z")


def test_cpu_byovm_is_installed_once_before_the_real_measurement_task():
    plays = yaml.safe_load((GUEST / "playbooks/cpu-tee-vm.yml").read_text())
    roles = [
        (index, task)
        for index, play in enumerate(plays)
        for task in play.get("tasks", [])
        if "ansible.builtin.include_role" in task
    ]
    byovm = [
        entry
        for entry in roles
        if entry[1]["ansible.builtin.include_role"]["name"] == "chutes-vm-guest"
    ]
    measurement = [
        entry
        for entry in roles
        if entry[1]["ansible.builtin.include_role"]["name"] == "rtmr3-measure"
    ]
    assert len(byovm) == len(measurement) == 1
    byovm_index, byovm_task = byovm[0]
    measurement_index, measurement_task = measurement[0]
    assert byovm_index < measurement_index
    assert byovm_task["when"] == "chutes_byovm | default(false) | bool"
    assert measurement_task["when"] == (
        "(tee_type | default('tdx')) not in ['sev-snp', 'snp', 'amd-snp']"
    )
    assert "rtmr3_runtime_service" in measurement_task["vars"]
    for index in (byovm_index, measurement_index):
        assert plays[index]["hosts"] == "vm"
        assert plays[index]["become"] is True
    wrapper = yaml.safe_load((GUEST / "playbooks/cpu-byovm.yml").read_text())
    assert len(wrapper) == 1
    assert wrapper[0]["ansible.builtin.import_playbook"] == "cpu-tee-vm.yml"
    assert wrapper[0]["vars"]["chutes_byovm"] is True


def _ansible_bool(value):
    # Ansible's `bool` filter semantics (final_img_path pipes debug_build through it).
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"yes", "on", "1", "true"}


def test_guest_variants_render_distinct_prepared_and_final_output_paths():
    shared = yaml.safe_load((GUEST / "playbooks/group_vars/host.yml").read_text())
    renderer = Environment(undefined=StrictUndefined)
    renderer.filters["bool"] = _ansible_bool
    outputs = {}
    for path in sorted(GUEST.glob("inventory.*.yml")):
        variables = yaml.safe_load(path.read_text())["all"]["vars"]
        context = dict(variables, img_dir="/build/images", vm_version="candidate")
        for field in ("prepared_img_path", "final_img_path"):
            rendered = renderer.from_string(shared[field]).render(context)
            assert (
                rendered not in outputs
            ), f"{path.name}:{field} overwrites {outputs.get(rendered)} at {rendered}"
            outputs[rendered] = f"{path.name}:{field}"
    assert outputs["/build/images/storage/candidate.qcow2"] == (
        "inventory.storage.yml:final_img_path"
    )


def test_cpu_vars_are_not_included_in_gpu_build():
    plays = yaml.safe_load((GUEST / "playbooks/gpu-tee-vm.yml").read_text())
    for play in plays:
        assert "../vars/cpu-release.yml" not in play.get("vars_files", [])
    # The GPU build takes the shared defaults, the CPU line's 26.04 values (cpu-release.yml
    # repeats them).
    shared = yaml.safe_load((GUEST / "playbooks/group_vars/host.yml").read_text())
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
    assert shared["ubuntu_version"] == "26.04"
    assert "resolute/release-20260823" in shared["ubuntu_base_image_url"]
    for key in ("ubuntu_version", "ubuntu_base_image_url", "ubuntu_base_image_sha256"):
        assert shared[key] == release[key], key


def test_fresh_build_creates_download_directory_before_base_download():
    tasks = yaml.safe_load((GUEST / "roles/run-vm/tasks/main.yml").read_text())
    directory = next(
        i
        for i, task in enumerate(tasks)
        if task.get("ansible.builtin.file", {}).get("path") == "{{ img_dir }}"
    )
    download = next(
        i
        for i, task in enumerate(tasks)
        if any("ansible.builtin.get_url" in child for child in task.get("block", []))
    )
    assert directory < download


def test_cpu_podman_uses_resolute_package_and_the_gpu_default_is_the_same_package():
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
    defaults = yaml.safe_load(
        (GUEST / "roles/chutes-agent/defaults/main.yml").read_text()
    )
    assert release["podman_package_version"] == "5.7.0+ds2-3build1"
    assert release["podman_package_base_url"] == (
        "https://snapshot.ubuntu.com/ubuntu/20260901T000000Z/pool/universe/p/podman"
    )
    assert release["podman_amd64_deb_sha256"] == (
        "bc8fbe3c31f0904550a9e6cb32363643fd34ad9b78553fda233b50caef2e11bd"
    )
    # The role default the GPU playbook takes is the CPU line's package.
    assert defaults["podman_package_version"] == "5.7.0+ds2-3build1"
    assert defaults["podman_package_base_url"] == release["podman_package_base_url"]
    assert defaults["podman_amd64_deb_sha256"] == (
        "bc8fbe3c31f0904550a9e6cb32363643fd34ad9b78553fda233b50caef2e11bd"
    )
    # The Podman tasks live in container-runtime.yml (main.yml includes
    # it in place; cpu-tee-vm.yml's pinned-runtime play runs it before the checkpoint cut).
    tasks = yaml.safe_load(
        (GUEST / "roles/chutes-agent/tasks/container-runtime.yml").read_text()
    )
    task = next(
        task for task in tasks if task["name"] == "Download exact Podman package"
    )
    download = task["ansible.builtin.get_url"]
    assert download["checksum"] == "sha256:{{ podman_amd64_deb_sha256 }}"
    # A transient snapshot failure is retried; each attempt is bounded.
    assert download["timeout"] == 60
    assert task["retries"] == 8 and task["delay"] == 15
    assert "until" not in task and "ignore_errors" not in task

    def url(**variables):
        values = {
            "apt_mirror": "https://snapshot.ubuntu.com/ubuntu/20260901T000000Z",
            "podman_package_base_url": release["podman_package_base_url"],
            "podman_package_version": release["podman_package_version"],
            **variables,
        }
        return (
            Environment(undefined=StrictUndefined)
            .from_string(download["url"])
            .render(**values)
        )

    canonical = (
        "https://snapshot.ubuntu.com/ubuntu/20260901T000000Z/pool/universe/p/podman/"
        "podman_5.7.0+ds2-3build1_amd64.deb"
    )
    # Without a build-time fetch URL: the pinned snapshot URL itself.
    assert url() == canonical
    assert url(apt_fetch_base_url="") == canonical
    # With one: the same snapshot path through it (the bytes are the checksum's either way).
    mirror = "http://mirror.example.test:8080/ubuntu/20260901T000000Z"
    assert url(apt_fetch_base_url=mirror) == (
        mirror + "/pool/universe/p/podman/podman_5.7.0+ds2-3build1_amd64.deb"
    )
    # A package URL outside apt_mirror (an overlay's own URL) is used as given.
    own = "http://mirror.example.test:8080/ubuntu/20260901T000000Z/pool/universe/p/podman"
    assert url(apt_fetch_base_url=mirror, podman_package_base_url=own) == (
        own + "/podman_5.7.0+ds2-3build1_amd64.deb"
    )
    assert url(
        apt_fetch_base_url=mirror,
        apt_mirror="https://snapshot.ubuntu.com/ubuntu/20260901T00000",
    ) == canonical


def test_verity_chroot_uses_existing_hook_runner_and_ignores_host_tmpdirs():
    role = yaml.safe_load((GUEST / "roles/dm-verity/tasks/main.yml").read_text())
    body = next(task["block"] for task in role[0]["block"] if "block" in task)
    install = next(task for task in body if task["name"].startswith("Install verity +"))
    regenerate = next(
        task for task in body if task["name"].startswith("Regenerate initramfs")
    )
    # dmsetup joins the chroot package list: the integrity helpers assert the private
    # <mapper>_dif dm-integrity table with it.
    assert (
        "apt-get install -y initramfs-tools cryptsetup-bin dmsetup overlayroot"
        in install["ansible.builtin.command"]
    )
    for task in (install, regenerate):
        command = task["ansible.builtin.command"].replace(
            "{{ verity_root_mount }}", "/guest"
        )
        command = command.replace("{{ verity_source_date_epoch }}", "1700000000")
        argv = shlex.split(command)
        env_command = argv[2 : argv.index("/bin/bash")]
        environment = dict(
            os.environ,
            TMPDIR="/builder-only",
            TMP="/builder-only",
            TEMP="/builder-only",
        )
        result = subprocess.run(
            [*env_command, "/bin/sh", "-c", 'test -z "${TMPDIR+x}${TMP+x}${TEMP+x}"'],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    verify = next(
        task
        for task in body
        if task["name"] == "Verify regenerated initramfs contains no baked random seed"
    )
    assert (
        "grep -Fx -- 'scripts/init-premount/verity-open'"
        in verify["ansible.builtin.shell"]
    )
