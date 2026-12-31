"""Security-critical privileged boot scripts and policy files stay in the RTMR3 measured-path
lists, so none can be swapped or added on the root image without changing the measurement.
"""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

REPO = Path(__file__).resolve().parents[2]
CPU_CONF = REPO / "ansible/guest/roles/rtmr3-measure/files/tdx-measure-cpu.conf"
GPU_PLATFORM_MANIFEST = (
    REPO / "ansible/guest/roles/rtmr3-measure/files/tdx-measure-gpu-platform.json"
)
RTMR3_SERVICE = REPO / "ansible/guest/roles/rtmr3-measure/files/rtmr3-extend.service"
RTMR3_RUNTIME = REPO / "ansible/guest/roles/rtmr3-measure/files/rtmr3-extend-runtime"
RTMR3_TASKS = REPO / "ansible/guest/roles/rtmr3-measure/tasks/main.yml"
CPU_PLAYBOOK = REPO / "ansible/guest/playbooks/cpu-tee-vm.yml"
# The mutable-root initramfs extender, which must not exist (its RTMR3 class is refused).
INITRAMFS_EXTENDER = (
    REPO / "ansible/guest/roles/rtmr3-measure/files/initramfs/rtmr3-measure"
)


def _measured_paths(conf: Path):
    return {
        ln.strip()
        for ln in conf.read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }


def test_gpu_privileged_boot_paths_are_explicitly_measured():
    manifest = json.loads(GPU_PLATFORM_MANIFEST.read_text())
    measured = set(manifest["shared"] + manifest["platform"])
    required = {
        "/etc/systemd/system/chutes-gpu-online-registration.service",
        "/opt/chutes-agent/chutes_agent/gpu_registrar.py",
    }
    missing = required - measured
    assert (
        not missing
    ), f"security-critical paths missing from RTMR3 measured list: {sorted(missing)}"


def test_platform_manifest_is_version_2_without_a_miner_mode():
    manifest = json.loads(GPU_PLATFORM_MANIFEST.read_text())

    assert manifest["schema"] == "chutes.gpu-rtmr3-path-manifest"
    assert manifest["version"] == 2
    # No fake empty miner mode: the key does not exist at all.
    assert set(manifest) == {"schema", "version", "shared", "platform"}
    required_shared = {
        "/etc/chutes-gpu/artifact-source.json",
        "/etc/chutes-gpu/gpu-platform-launch-profiles.json",
        "/etc/chutes-gpu/miner-absence.json",
        "/etc/chutes-gpu/rtmr3-paths.json",
        "/opt/chutes-agent/chutes_agent/gpu_boot_gate.py",
        "/usr/local/sbin/rtmr3-extend-runtime",
    }
    assert required_shared <= set(manifest["shared"])
    # The miner surface never enters the platform-only measurement.
    forbidden = {
        "/etc/systemd/system/chutes-gpu-miner.target",
        "/etc/systemd/system/chutes-gpu-infra-presence.service",
        "/etc/chutes-gpu/gpu-tdx-launch-profiles.json",
        "/usr/local/bin/k3s",
    }
    assert not forbidden & (set(manifest["shared"]) | set(manifest["platform"]))


def test_runtime_rtmr3_chain_paths_are_declared_for_cpu_and_gpu():
    required = {
        "/usr/local/bin/tdx-rtmr-extend",
        "/usr/local/sbin/rtmr3-extend-runtime",
        "/etc/systemd/system/rtmr3-extend.service",
        "/etc/systemd/system/attestation-service.service.d/30-require-rtmr3.conf",
        "/etc/systemd/system/chutes-agent.service.d/30-require-rtmr3.conf",
        # Fail-closed boot hardening (gate, unit, drop-ins, refused kernel modules).
        "/etc/systemd/system/chutes-boot-hardening-gate.service",
        "/usr/local/sbin/chutes-boot-hardening-gate",
        "/etc/systemd/system/chutes-config-volume.service.d/30-require-boot-hardening.conf",
        "/etc/systemd/system/attestation-service.service.d/30-require-boot-hardening.conf",
        "/etc/systemd/system/chutes-agent.service.d/30-require-boot-hardening.conf",
        "/etc/systemd/system/chutes-vm-boot-gate.service.d/30-require-boot-hardening.conf",
        "/etc/modprobe.d/chutes-no-vsock.conf",
        "/etc/modprobe.d/chutes-no-sctp-smc.conf",
        "/etc/modprobe.d/chutes-no-vmgenid.conf",
        # The TDX owner lifecycle Requires= the RTMR3 extension.
        "/etc/systemd/system/chutes-vm-boot-gate.service.d/30-require-rtmr3.conf",
        "/etc/systemd/system/chutes-vm-guest.service.d/30-require-rtmr3.conf",
        # The CPU attestation front's nginx drop-ins (parity with the GPU list).
        "/etc/systemd/system/nginx.service.d",
    }

    missing = required - _measured_paths(CPU_CONF)
    assert not missing, f"CPU RTMR3 paths missing: {sorted(missing)}"
    gpu_paths = set(json.loads(GPU_PLATFORM_MANIFEST.read_text())["shared"])
    assert {
        "/usr/local/bin/tdx-rtmr-extend",
        "/usr/local/sbin/rtmr3-extend-runtime",
        "/etc/systemd/system/rtmr3-extend.service",
    } <= gpu_paths


def test_runtime_rtmr3_excludes_dynamic_ssh_keys_and_precedes_attestation():
    service = RTMR3_SERVICE.read_text()
    runtime = runpy.run_path(str(RTMR3_RUNTIME))

    assert "After=" in service and "chutes-config-volume.service" in service
    assert "chutes-ssh-hostkeys.service" not in service
    assert "attestation-service.service" in service
    assert "chutes-agent.service" in service
    assert "FailureAction=poweroff-force" in service
    assert runtime["excluded_dynamic_file"](Path("/etc/ssh/ssh_host_ed25519_key"))
    assert runtime["excluded_dynamic_file"](Path("/etc/ssh/ssh_host_ed25519_key.pub"))
    assert not runtime["excluded_dynamic_file"](Path("/etc/ssh/sshd_config"))


def test_runtime_rtmr3_is_scoped_to_dm_verity_cpu_images():
    """The runtime extender is the only RTMR3 class; a build whose
    ``rtmr3_runtime_service`` is not true stops at the role's first task."""
    tasks = RTMR3_TASKS.read_text()
    playbook = CPU_PLAYBOOK.read_text()

    assert "rtmr3_runtime_service: >-" in playbook
    assert "force_dm_verity | default(false) | bool" in playbook
    assert "not (debug_build | default(false) | bool)" in playbook
    assert "when: rtmr3_runtime_service | default(false)" in tasks
    assert "when: not (rtmr3_runtime_service" not in tasks
    assert "initramfs/rtmr3-measure" not in tasks
    assert not INITRAMFS_EXTENDER.exists()
    first = yaml.safe_load(tasks)[0]
    assert first["name"] == "Refuse the mutable-root initramfs RTMR3 class"
    assert first["ansible.builtin.assert"]["that"] == [
        "rtmr3_runtime_service | default(false) | bool"
    ]


def test_platform_manifest_lists_are_sorted_and_unique():
    """Both lists are consumed in order by the extender; a duplicate or an
    unsorted insertion silently changes the runtime RTMR3 value."""
    manifest = json.loads(GPU_PLATFORM_MANIFEST.read_text())
    shared = manifest["shared"]
    assert shared == sorted(set(shared)), "shared paths must be sorted and unique"
    # The platform list's order is measured; it must stay unique.
    platform = manifest["platform"]
    assert len(platform) == len(set(platform))
    assert all(path.startswith("/") for path in shared + platform)
    assert not set(shared) & set(platform)


BOOT_HARDENING_LINES = (
    "/etc/chutes-boot-hardening/pci-topology-lock.rules",
    "/etc/modprobe.d/chutes-no-sctp-smc.conf",
    "/etc/modprobe.d/chutes-no-vmgenid.conf",
    "/etc/modprobe.d/chutes-no-vsock.conf",
    "/etc/systemd/system/chutes-boot-hardening-gate.service",
    "/etc/systemd/system/chutes-config-volume.service.d",
    "/etc/systemd/system/chutes-gpu-prerequisites.target.d",
    "/etc/systemd/system/chutes-pci-topology-lock.service",
    "/usr/local/sbin/chutes-boot-hardening-gate",
    "/usr/local/sbin/chutes-pci-topology-lock",
    "/usr/local/sbin/chutes-pci-topology-violation",
)
GPU_BYOVM_MANIFEST = (
    REPO / "ansible/guest/roles/rtmr3-measure/files/tdx-measure-gpu-byovm.json"
)


def test_boot_hardening_paths_are_measured_on_both_gpu_image_classes():
    """The platform manifest measures the eleven boot-hardening paths; the BYOVM manifest measures
    ten (its owner lock drop-in lives under its listed chutes-vm-guest.service.d) and the owner
    gate drop-in directory; every list stays sorted/unique.
    """
    platform = json.loads(GPU_PLATFORM_MANIFEST.read_text())
    byovm = json.loads(GPU_BYOVM_MANIFEST.read_text())
    assert set(BOOT_HARDENING_LINES) <= set(platform["shared"])
    byovm_expected = {
        line
        for line in BOOT_HARDENING_LINES
        if line != "/etc/systemd/system/chutes-gpu-prerequisites.target.d"
    }
    assert byovm_expected <= set(byovm["shared"])
    assert (
        "/etc/systemd/system/chutes-gpu-prerequisites.target.d" not in byovm["shared"]
    )
    assert "/etc/systemd/system/chutes-vm-boot-gate.service.d" in byovm["platform"]
    assert "/etc/systemd/system/chutes-vm-guest.service.d" in byovm["platform"]
    for manifest in (platform, byovm):
        assert manifest["shared"] == sorted(set(manifest["shared"]))
        assert len(manifest["platform"]) == len(set(manifest["platform"]))
        assert not set(manifest["shared"]) & set(manifest["platform"])
    # Symlinks (generator masks) are never listed on GPU manifests.
    for manifest in (platform, byovm):
        assert not any(
            entry.startswith("/etc/systemd/system-generators")
            for entry in manifest["shared"] + manifest["platform"]
        )


GPU_CC_STATE_MODULE = "/opt/chutes-agent/chutes_agent/gpu_cc_state.py"


def test_gpu_cc_state_module_is_measured_on_every_gpu_image_class():
    """The guest CC-state module is in the platform manifest's sorted ``shared`` list; the BYOVM
    manifest measures the whole agent package directory, so it has no entry of its own."""
    platform = json.loads(GPU_PLATFORM_MANIFEST.read_text())
    byovm = json.loads(GPU_BYOVM_MANIFEST.read_text())
    assert GPU_CC_STATE_MODULE in platform["shared"]
    assert platform["shared"] == sorted(set(platform["shared"]))
    assert GPU_CC_STATE_MODULE not in platform["platform"]
    assert "/opt/chutes-agent/chutes_agent" in byovm["shared"]
    assert GPU_CC_STATE_MODULE not in byovm["shared"] + byovm["platform"]
    assert (REPO / "src/chutes-agent/chutes_agent/gpu_cc_state.py").is_file()


def test_platform_manifest_measures_the_standalone_attestation_proxy():
    """The standalone nginx task (attestation-service role, files/standalone-proxy) installs the
    GPU owner/verifier listener and nginx's ordering drop-in; every file it installs is
    runtime-measured. No guest-internal attestation interface (``attest0``) is measured.
    """
    role = REPO / "ansible/guest/roles/attestation-service"
    tasks = yaml.safe_load(
        (role / "tasks/deploy-standalone-attestation-proxy.yml").read_text()
    )
    installed = set()
    for task in tasks:
        copy = task.get("ansible.builtin.copy")
        if not copy:
            continue
        dest = copy["dest"]
        if "loop" in task:
            installed.update(
                dest.replace("{{ item.dest }}", item["dest"]) for item in task["loop"]
            )
        else:
            installed.add(dest)
    assert installed == {
        "/etc/nginx/conf.d/chutes-owner-evidence.conf",
        "/etc/systemd/system/nginx.service.d/10-chutes-attestation-proxy.conf",
    }
    shared = set(json.loads(GPU_PLATFORM_MANIFEST.read_text())["shared"])
    for path in installed:
        assert path in shared or str(Path(path).parent) in shared, path
    assert {source.name for source in (role / "files/standalone-proxy").iterdir()} == {
        "chutes-owner-evidence.conf",
        "nginx-chutes-attestation-proxy.conf",
    }
    assert not any("attest0" in path for path in shared)


# Every GPU image installs the owner listener (there is no internal-only proxy conf). The cpu
# family measures the rendered CPU attestation front ([True-cpu]) or no nginx conf at all
# ([False-cpu], e.g. an owner image).
@pytest.mark.parametrize(
    "owner_access,family",
    [(False, "cpu"), (True, "cpu"), (True, "platform")],
    ids=["False-cpu", "True-cpu", "True-platform"],
)
def test_proxy_includes_match_baked_runtime_and_predicted_measurement(
    tmp_path, monkeypatch, family, owner_access
):
    """Optional owner configuration contributes its bytes only when installed."""
    root = tmp_path / "root"
    proxy_dir = root / "etc/nginx/conf.d"
    proxy_dir.mkdir(parents=True)
    sources = REPO / "ansible/guest/roles/attestation-service/files/standalone-proxy"
    filenames = []
    contents = {}
    if owner_access and family == "platform":
        filenames.append("chutes-owner-evidence.conf")
        contents["chutes-owner-evidence.conf"] = (
            sources / "chutes-owner-evidence.conf"
        ).read_bytes()
    elif owner_access:
        from jinja2 import Environment, StrictUndefined

        template = (
            REPO
            / "ansible/guest/roles/attestation-service/templates/chutes-cpu-attestation.conf.j2"
        ).read_text()
        filenames.append("chutes-cpu-attestation.conf")
        contents["chutes-cpu-attestation.conf"] = (
            Environment(undefined=StrictUndefined)
            .from_string(template)
            .render(tee_type="tdx", provider="bare-metal")
            .encode()
        )
    expected_files = []
    for filename in filenames:
        path = proxy_dir / filename
        path.write_bytes(contents[filename])
        expected_files.append(path)

    conf = root / "etc/tdx-measure.conf"
    manifest_path = root / "etc/chutes-gpu/rtmr3-paths.json"
    if family == "platform":
        # Exercise the actual platform manifest's nginx entries without needing
        # unrelated NVIDIA binaries or a full guest root for this fixture.
        manifest = json.loads(GPU_PLATFORM_MANIFEST.read_text())
        paths = [path for path in manifest["shared"] if path.startswith("/etc/nginx/")]
        manifest = dict(manifest, shared=paths, platform=[])
        manifest_path.parent.mkdir(parents=True)
        manifest_path.write_text(json.dumps(manifest))
        mode = "platform"
    else:
        conf.write_text(CPU_CONF.read_text())
        # CPU variants without nginx are legitimate; retain another measured
        # file so an empty proxy directory does not imply an empty whole root.
        passwd = root / "etc/passwd"
        passwd.write_text("root:x:0:0:root:/root:/bin/bash\n")
        expected_files.append(passwd)
        mode = None

    predictor = runpy.run_path(str(REPO / "guest-tools/scripts/rtmr3-predict.py"))
    paths, strict = predictor["_configured_paths"](root, mode)
    entries = predictor["_collect_entries"](root, paths, strict=strict)
    expected_files.sort()
    assert [path for _, path in entries] == expected_files

    runtime = runpy.run_path(str(RTMR3_RUNTIME))
    runtime_globals = runtime["configured_files"].__globals__
    runtime_globals["GPU_MANIFEST"] = manifest_path
    runtime_globals["CONF"] = conf
    cmdline = tmp_path / "cmdline"
    cmdline.write_text("management_mode=platform")
    runtime_globals["CMDLINE"] = cmdline
    configured_paths = runtime_globals["configured_paths"]
    runtime_globals["configured_paths"] = lambda: [
        root / str(path).lstrip("/") for path in configured_paths()
    ]
    assert runtime["configured_files"]() == expected_files

    # Run the actual baseline helper's Python body against fixture-rooted
    # paths. Its shell chattr operations and every hardware operation stay out.
    rooted_conf = tmp_path / "baseline.conf"
    rooted_conf.write_text("".join(f"{root / path.lstrip('/')}\n" for path in paths))
    rooted_manifest = tmp_path / "baseline-manifest.json"
    if strict:
        rooted_manifest.write_text(
            json.dumps(
                dict(manifest, shared=[str(root / path.lstrip("/")) for path in paths])
            )
        )
    baseline = tmp_path / "expected-hashes"
    helper = REPO / "ansible/guest/roles/rtmr3-measure/files/rtmr3-bake-baseline"
    body = helper.read_text().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    with monkeypatch.context() as patch:
        patch.setattr(
            sys,
            "argv",
            [str(helper), str(rooted_conf), str(rooted_manifest), str(baseline)],
        )
        exec(compile(body, str(helper), "exec"), {"__name__": "__main__"})
    runtime_globals["EXPECTED_HASHES"] = baseline
    assert runtime["expected_hashes"]() == {
        str(path): hashlib.sha384(path.read_bytes()).hexdigest()
        for path in expected_files
    }

    before = predictor["predict_rtmr3"](root, "ab" * 32, mode)
    # A CPU root without an nginx conf still proves the measurement moves with a measured file.
    changed = proxy_dir / filenames[-1] if filenames else expected_files[-1]
    changed.write_bytes(changed.read_bytes() + b"\n# changed measured policy\n")
    assert predictor["predict_rtmr3"](root, "ab" * 32, mode) != before
    assert (
        hashlib.sha384(changed.read_bytes()).hexdigest()
        != runtime["expected_hashes"]()[str(changed)]
    )


def test_cpu_variants_without_any_proxy_configuration_remain_measurable(tmp_path):
    etc = tmp_path / "etc"
    etc.mkdir()
    (etc / "tdx-measure.conf").write_text(CPU_CONF.read_text())
    passwd = etc / "passwd"
    passwd.write_bytes(b"root:x:0:0:root:/root:/bin/bash\n")
    predictor = runpy.run_path(str(REPO / "guest-tools/scripts/rtmr3-predict.py"))
    paths, strict = predictor["_configured_paths"](tmp_path, None)
    assert not strict
    assert predictor["_collect_entries"](tmp_path, paths, strict=strict) == [
        ("/etc/passwd", passwd)
    ]


def test_platform_proxy_directory_remains_required_and_nonempty(tmp_path):
    manifest = json.loads(GPU_PLATFORM_MANIFEST.read_text())
    paths = [path for path in manifest["shared"] if path.startswith("/etc/nginx/")]
    predictor = runpy.run_path(str(REPO / "guest-tools/scripts/rtmr3-predict.py"))
    with pytest.raises(ValueError, match="required GPU measured path is missing"):
        predictor["_collect_entries"](tmp_path, paths, strict=True)
    (tmp_path / "etc/nginx/conf.d").mkdir(parents=True)
    with pytest.raises(ValueError, match="GPU measured directory has no regular files"):
        predictor["_collect_entries"](tmp_path, paths, strict=True)
