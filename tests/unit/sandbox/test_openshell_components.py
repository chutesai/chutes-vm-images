"""The OpenShell variant's TD components: the pinned release, the offline images, the precreate
hook, the per-sandbox configuration, the telemetry check, the name-service check and the gateway
client's argv."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest
import yaml
from chutes_sandbox.openshell import (
    configs,
    gateway,
    hook,
    images,
    layout,
    nss,
    release,
    telemetry,
)
from chutes_sandbox_common import openshell_policy as op

REPO = Path(__file__).resolve().parents[3]
ROLE = REPO / "ansible" / "guest" / "roles" / "sandbox-node"
# The four checksum files as the v0.1.10 release publishes them (byte copies; their sha256s equal
# the GitHub API asset digests).
RELEASE_FIXTURES = REPO / "tests" / "fixtures" / "openshell_release_v0_1_10"


# --- the pinned release ------------------------------------------------------------------------


def test_the_pin_is_the_recorded_v0_1_10_and_the_roles():
    """The role downloads exactly the pin's assets with the pin's digests."""
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text("utf-8"))
    assets = {
        item["name"]: item["sha256"] for item in defaults["sandbox_openshell_assets"]
    }
    assert assets == {**release.TARBALLS, **release.CHECKSUM_FILES}
    assert defaults["sandbox_openshell_release_url"] == release.RELEASE_URL
    assert release.RELEASE_URL == (
        "https://github.com/ai-openshell/openshell/releases/download/v0.1.10/"
    )
    assert defaults["sandbox_openshell_denied_names"] == list(release.DENIED_NAMES)
    assert defaults["sandbox_openshell_bin_dir"] == str(release.BIN_DIR)
    assert defaults["sandbox_openshell_image_archives"] == str(layout.IMAGE_ARCHIVES)
    assert "sandbox_openshell_image_store" not in defaults
    # The unpacked digests.
    assert release.session_binaries() == {
        "gateway": "ae8aeaf1e498ae605bc81953a941daffe0fd150c6b69ac46df90341c34f7619c",
        "sandbox": "31c58b2d4acadd1fd9b13033522e77b55bd80e00fe51e786579b00d9597a4900",
        "supervisor": "68809b32ac13f1eb520eaa7c79242d4d4a8454642a2cfdc0598be95236eb06c2",
    }
    assert release.BINARIES["cli"][2] == (
        "d5a9917ac5b774f15f98b3a5f5a5ccc5297bbe5a0bcc81dac7e12244c44e6c70"
    )
    assert set(release.CHECKSUM_FILE_OF.values()) == set(release.CHECKSUM_FILES)
    assert release.pin_table()["version"] == "0.1.10"
    assert images.RUNTIME_REFERENCE.endswith(":0.1.10")
    assert images.SUPERVISOR_REFERENCE.endswith(":0.1.10")


def test_the_pin_reads_the_releases_own_checksum_files():
    """Each published checksum file is the pinned one and lists the pinned tarballs at their
    pinned digests, so the role's build-time checks accept the release as published."""
    listed: dict = {}
    for name in release.CHECKSUM_FILES:
        data = (RELEASE_FIXTURES / name).read_bytes()
        listed.update(release.check_checksum_file(name, data))
    assert {name: listed[name] for name in release.TARBALLS} == release.TARBALLS
    for tarball, name in release.CHECKSUM_FILE_OF.items():
        data = (RELEASE_FIXTURES / name).read_bytes()
        assert f"{release.TARBALLS[tarball]}  {tarball}".encode() in data.splitlines()


def _stand_in_pin(monkeypatch, tmp_path: Path) -> dict:
    """A stand-in release in ``tmp_path`` (fixed bytes), with the pin pointed at it."""
    binaries = {}
    tarballs = {}
    for key, (tarball, executable, _) in release.BINARIES.items():
        data = f"stand-in {executable}".encode()
        archive = release.tar_member_bytes(f"release/{executable}", data)
        (tmp_path / tarball).write_bytes(archive)
        tarballs[tarball] = hashlib.sha256(archive).hexdigest()
        binaries[key] = (tarball, executable, hashlib.sha256(data).hexdigest())
    checksum_files = {}
    for name in release.CHECKSUM_FILES:
        listing = "".join(
            f"{tarballs[tarball]}  {tarball}\n"
            for tarball, file in release.CHECKSUM_FILE_OF.items()
            if file == name
        ).encode()
        (tmp_path / name).write_bytes(listing)
        checksum_files[name] = hashlib.sha256(listing).hexdigest()
    monkeypatch.setattr(release, "TARBALLS", tarballs)
    monkeypatch.setattr(release, "CHECKSUM_FILES", checksum_files)
    monkeypatch.setattr(release, "BINARIES", binaries)
    return binaries


def test_install_checks_every_asset_and_binary(monkeypatch, tmp_path):
    binaries = _stand_in_pin(monkeypatch, tmp_path)
    bin_dir = tmp_path / "bin"
    installed = release.install(tmp_path, bin_dir)
    assert installed == {key: entry[2] for key, entry in binaries.items()}
    assert release.check_installed(bin_dir) == installed
    assert (bin_dir / "openshell-gateway").stat().st_mode & 0o777 == 0o555
    # A changed installed binary is refused.
    target = bin_dir / "openshell-supervisor"
    target.chmod(0o755)
    target.write_bytes(b"other")
    with pytest.raises(release.ReleaseMismatch):
        release.check_installed(bin_dir)


def test_install_refuses_a_tarball_or_checksum_file_off_the_pin(monkeypatch, tmp_path):
    _stand_in_pin(monkeypatch, tmp_path)
    name = next(iter(release.TARBALLS))
    (tmp_path / name).write_bytes(release.tar_member_bytes("x", b"y"))
    with pytest.raises(release.ReleaseMismatch):
        release.install(tmp_path, tmp_path / "bin")
    with pytest.raises(release.ReleaseMismatch):
        release.check_checksum_file("openshell-checksums-sha256.txt", b"tampered")


def test_extract_binary_refuses_links_and_duplicates(tmp_path):
    archive = tmp_path / "a.tar.gz"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        info = tarfile.TarInfo("dir/openshell")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    archive.write_bytes(buffer.getvalue())
    with pytest.raises(release.ReleaseMismatch):
        release.extract_binary(archive, "openshell")


# --- the offline images ------------------------------------------------------------------------


def test_the_images_are_deterministic_and_laid_out_as_upstreams():
    runtime = images.runtime_image(b"sandbox-binary")
    again = images.runtime_image(b"sandbox-binary")
    assert runtime.image_id == again.image_id and runtime.layer == again.layer
    config = json.loads(runtime.config)
    assert config["config"]["Entrypoint"] == ["/openshell-sandbox"]
    assert config["config"]["User"] == "65532:65532"
    assert "created" not in config
    with tarfile.open(fileobj=io.BytesIO(runtime.layer)) as tar:
        (member,) = tar.getmembers()
        assert (member.name, member.mode, member.mtime, member.uid) == (
            "openshell-sandbox",
            0o555,
            0,
            0,
        )
    assert images.runtime_image(b"other").image_id != runtime.image_id


def test_the_supervisor_image_carries_its_closure_and_a_files_only_name_service():
    supervisor = images.supervisor_image(
        b"supervisor-binary",
        {
            "/lib/x86_64-linux-gnu/libc.so.6": b"libc",
            "/lib64/ld-linux-x86-64.so.2": b"ld",
        },
        b"ca bundle",
    )
    with tarfile.open(fileobj=io.BytesIO(supervisor.layer)) as tar:
        names = [member.name for member in tar.getmembers()]
        nsswitch = tar.extractfile("etc/nsswitch.conf").read().decode()
    files = [
        name
        for name in names
        if not name.endswith("/") and "." in name or name == "openshell-supervisor"
    ]
    assert files == sorted(files)  # one deterministic order
    assert "openshell-supervisor" in names and "lib/x86_64-linux-gnu/libc.so.6" in names
    assert "etc/ssl/certs/ca-certificates.crt" in names
    nss.check_nsswitch(nsswitch)
    assert json.loads(supervisor.config)["config"]["Entrypoint"] == [
        "/openshell-supervisor"
    ]
    with pytest.raises(ValueError):
        images.supervisor_image(b"x", {"../escape": b""}, b"")


def test_ldd_closure_reads_paths_and_refuses_a_missing_library():
    output = (
        "\tlinux-vdso.so.1 (0x00007ffc)\n"
        "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f00)\n"
        "\t/lib64/ld-linux-x86-64.so.2 (0x00007f01)\n"
    )
    assert images.ldd_closure(output) == [
        "/lib/x86_64-linux-gnu/libc.so.6",
        "/lib64/ld-linux-x86-64.so.2",
    ]
    with pytest.raises(ValueError):
        images.ldd_closure("\tlibz.so.1 => not found\n")


def _built() -> dict:
    return {
        "runtime": images.runtime_image(b"a"),
        "supervisor": images.supervisor_image(b"b", {}, b"c"),
    }


def test_each_image_is_its_own_reproducible_oci_archive_pinned_by_the_record(
    tmp_path,
):
    """podman 5.7.0 loads one image per OCI archive, so each image has its own archive, byte-equal
    between builds, and the record pins each archive's sha256 and image id."""
    built = _built()
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    record = images.write_archives(first, built)
    assert images.write_archives(second, built) == record
    assert images.parse_record(json.loads(json.dumps(record))) == record
    assert sorted(path.name for path in first.iterdir()) == [
        "runtime.tar",
        "supervisor.tar",
    ]
    for name, item in built.items():
        target = first / images.archive_file(name)
        assert target.read_bytes() == (second / target.name).read_bytes()
        assert target.stat().st_mode & 0o777 == 0o444
        assert record[name] == {
            "archive_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "id": item.image_id,
        }
        with tarfile.open(target) as tar:
            index = json.loads(tar.extractfile("index.json").read())
            names = set(tar.getnames())
        (entry,) = index["manifests"]
        assert entry["annotations"]["org.opencontainers.image.ref.name"] == (
            images.REFERENCES[name]
        )
        assert {
            f"blobs/sha256/{item.image_id.split(':')[1]}",
            f"blobs/sha256/{item.layer_sha256}",
            f"blobs/sha256/{hashlib.sha256(item.manifest).hexdigest()}",
        } == {name for name in names if name.startswith("blobs/sha256/")}
    # Written again over the read-only archives, the bytes are the same; the start's check
    # (``images.check_archives``) holds them to the record.
    assert images.write_archives(first, built) == record
    images.check_archives(record, first)
    with pytest.raises(ValueError):
        images.check_archives(
            {**record, "runtime": {**record["runtime"], "archive_sha256": "0" * 64}},
            first,
        )
    with pytest.raises(ValueError):
        images.write_archives(tmp_path, {"runtime": built["runtime"]})
    with pytest.raises(ValueError):
        images.write_archives(
            tmp_path, {"runtime": built["supervisor"], "supervisor": built["runtime"]}
        )
    with pytest.raises(ValueError):
        images.archive_file("images")


def test_the_install_tool_writes_the_archives_and_records_byte_equal_twice(
    monkeypatch, tmp_path
):
    """The role's install step (``openshell_install.py``) at unit scale: two runs from the
    same downloads write byte-equal archives and records (the A = B builds), no more."""
    import subprocess

    import openshell_install

    downloads = tmp_path / "downloads"
    downloads.mkdir()
    _stand_in_pin(monkeypatch, downloads)
    library = tmp_path / "lib" / "libc.so.6"
    library.parent.mkdir()
    library.write_bytes(b"stand-in libc")
    ca_bundle = tmp_path / "ca-certificates.crt"
    ca_bundle.write_bytes(b"stand-in CA bundle")

    def ldd(argv, **kwargs):
        assert argv[0] == "/usr/bin/ldd" and kwargs["check"] is True
        return subprocess.CompletedProcess(
            argv, 0, stdout=f"\tlibc.so.6 => {library} (0x00007f00)\n", stderr=""
        )

    monkeypatch.setattr(openshell_install.subprocess, "run", ldd)
    outputs = []
    for run in ("a", "b"):
        root = tmp_path / run
        for directory in ("bin", "images", "etc"):
            (root / directory).mkdir(parents=True)
        assert (
            openshell_install.main(
                [
                    "--downloads", str(downloads),
                    "--bin-dir", str(root / "bin"),
                    "--archive-dir", str(root / "images"),
                    "--images-record", str(root / "etc/images.json"),
                    "--release-record", str(root / "etc/release.json"),
                    "--ca-bundle", str(ca_bundle),
                ]
            )  # fmt: skip
            == 0
        )
        outputs.append(
            {
                str(path.relative_to(root)): path.read_bytes()
                for path in sorted(root.rglob("*"))
                if path.is_file()
            }
        )
    assert outputs[0] == outputs[1]
    assert sorted(outputs[0]) == [
        "bin/openshell",
        "bin/openshell-gateway",
        "bin/openshell-sandbox",
        "bin/openshell-supervisor",
        "etc/images.json",
        "etc/release.json",
        "images/runtime.tar",
        "images/supervisor.tar",
    ]
    record = images.parse_record(json.loads(outputs[0]["etc/images.json"]))
    for name in images.IMAGE_NAMES:
        archive = outputs[0][f"images/{name}.tar"]
        assert record[name]["archive_sha256"] == hashlib.sha256(archive).hexdigest()
    document = json.loads(outputs[0]["etc/release.json"])
    assert document["images"] == record
    assert document["supervisor_libraries"] == {
        str(library): hashlib.sha256(b"stand-in libc").hexdigest()
    }


def test_the_image_record_is_exactly_two_archives_and_ids():
    good = {
        name: {"archive_sha256": "a" * 64, "id": "sha256:" + "b" * 64}
        for name in images.IMAGE_NAMES
    }
    assert images.parse_record(good) == good
    for bad in (
        # the earlier record's shape: bare ids
        {name: entry["id"] for name, entry in good.items()},
        {"runtime": good["runtime"]},
        {**good, "gateway": good["runtime"]},
        {**good, "runtime": {**good["runtime"], "reference": "x"}},
        {**good, "runtime": {"id": good["runtime"]["id"]}},
        {**good, "runtime": {**good["runtime"], "archive_sha256": "A" * 64}},
        {**good, "runtime": {**good["runtime"], "id": "b" * 64}},
        {**good, "supervisor": {**good["supervisor"], "id": "sha256:" + "b" * 63}},
        [good],
    ):
        with pytest.raises(ValueError):
            images.parse_record(bad)


# --- the precreate hook ------------------------------------------------------------------------

HOOK_CONFIG = {
    "cgroup_parent": None,
    "masks": ["/proc/bus/pci", "/sys/bus/pci", "/sys/kernel/config"],
    "supervisor": {"cpu_millis": 500, "memory_bytes": 536870912, "pids_max": 512},
    "tmpfs_masks": ["/sys/devices/pci0000:00"],
    "workload": {"cpuset": "1-3", "memory_bytes": 10737418240},
}


def _spec(entry: str, **linux) -> dict:
    return {
        "process": {"args": [entry, "sleep", "infinity"]},
        "linux": dict(linux),
        "mounts": [],
    }


def test_the_hook_masks_and_limits_the_workload():
    spec = hook.apply(
        _spec(
            hook.WORKLOAD_ENTRY,
            maskedPaths=["/proc/kcore"],
            resources={"memory": {"limit": 10737418240}},
        ),
        HOOK_CONFIG,
    )
    assert spec["linux"]["maskedPaths"] == ["/proc/kcore", *HOOK_CONFIG["masks"]]
    assert spec["linux"]["resources"]["cpu"]["cpus"] == "1-3"
    assert spec["linux"]["resources"]["memory"] == {
        "limit": 10737418240,
        "swap": 10737418240,
    }
    (mount,) = spec["mounts"]
    assert (
        mount["destination"] == "/sys/devices/pci0000:00" and "ro" in mount["options"]
    )
    assert "cgroupsPath" not in spec["linux"]


@pytest.mark.parametrize("incoming", [21474836480, -1, 10737418240, None, 1])
def test_the_hook_holds_the_workloads_swap_to_its_memory_whatever_podman_filled(
    incoming,
):
    """Podman fills the OCI swap as 2 x the memory limit when the driver sets the memory only (the
    twin's hook saw 21474836480 for a 10737418240 limit); the read-back refuses any swap past the
    memory, so the hook sets it equal, always."""
    memory = {"limit": 10737418240}
    if incoming is not None:
        memory["swap"] = incoming
    spec = hook.apply(
        _spec(hook.WORKLOAD_ENTRY, resources={"memory": memory}), HOOK_CONFIG
    )
    assert spec["linux"]["resources"]["memory"] == {
        "limit": 10737418240,
        "swap": 10737418240,
    }


def test_the_hook_sets_the_supervisors_fixed_limits_whatever_the_template():
    spec = hook.apply(
        _spec(
            hook.SUPERVISOR_ENTRY,
            resources={"memory": {"limit": 4 << 30}, "pids": {"limit": 2048}},
        ),
        {**HOOK_CONFIG, "cgroup_parent": "/chutes-sandboxes/k"},
    )
    resources = spec["linux"]["resources"]
    assert resources["memory"] == {"limit": 536870912, "swap": 536870912}
    assert resources["cpu"] == {"period": 100000, "quota": 50000}
    assert resources["pids"] == {"limit": 512}
    assert spec["linux"]["cgroupsPath"] == "/chutes-sandboxes/k/supervisor"


def test_the_hook_leaves_the_reference_container_but_its_masks_and_refuses_others():
    reference = _spec("/openshell-sandbox")
    reference["annotations"] = {hook.ROLE_ANNOTATION: "reference"}
    out = hook.apply(reference, HOOK_CONFIG)
    assert (
        "resources" not in out["linux"]
        and out["linux"]["maskedPaths"] == HOOK_CONFIG["masks"]
    )
    with pytest.raises(hook.HookRefused):
        hook.apply(_spec("/bin/sh"), HOOK_CONFIG)
    with pytest.raises(hook.HookRefused):
        hook.apply(_spec(hook.WORKLOAD_ENTRY), {**HOOK_CONFIG, "masks": ["relative"]})
    with pytest.raises(hook.HookRefused):
        hook.apply(
            _spec(hook.WORKLOAD_ENTRY),
            {**HOOK_CONFIG, "supervisor": {"memory_bytes": 1}},
        )


def test_the_hook_program_runs_isolated_and_fails_closed(tmp_path, monkeypatch, capsys):
    config = tmp_path / "hook.json"
    config.write_text(json.dumps(HOOK_CONFIG))
    monkeypatch.setattr(
        "sys.stdin",
        io.TextIOWrapper(io.BytesIO(json.dumps(_spec(hook.WORKLOAD_ENTRY)).encode())),
    )
    assert hook.main(["hook.py", str(config)]) == 0
    assert (
        json.loads(capsys.readouterr().out)["linux"]["resources"]["cpu"]["cpus"]
        == "1-3"
    )
    monkeypatch.setattr(
        "sys.stdin", io.TextIOWrapper(io.BytesIO(json.dumps(_spec("/x")).encode()))
    )
    assert hook.main(["hook.py", str(config)]) == 1
    source = Path(hook.__file__).read_text("utf-8")
    assert (
        "import chutes" not in source and "from chutes" not in source
    )  # stdlib only (-I)


# --- configuration -----------------------------------------------------------------------------


def _render(tmp_path: Path, program: Path) -> tuple:
    lay = layout.Layout("0f5b5c2a-0000-4000-8000-000000000001", tmp_path / "run")
    digests = configs.render(
        lay,
        pids_max=4096,
        graphroot=tmp_path / "store/openshell/root",
        runroot=tmp_path / "store/openshell/runroot",
        tmpdir=tmp_path / "store/openshell/tmp",
        image_stores=[lay.image_store, tmp_path / "store/root"],
        mask_args=[
            "--security-opt=mask=/proc/bus/pci:/sys/bus/pci",
            "--mount=type=tmpfs,destination=/sys/devices/pci0000:00,ro=true,notmpcopyup",
        ],
        cpuset="1-3",
        workload_memory=10737418240,
        supervisor_image="sha256:" + "a" * 64,
        runtime_image="sha256:" + "b" * 64,
        relay_ca=False,
        hook_program=program,
    )
    return lay, digests


def test_the_service_configuration_is_placements(tmp_path):
    program = tmp_path / "hook.py"
    program.write_bytes(Path(hook.__file__).read_bytes())
    lay, digests = _render(tmp_path, program)
    conf = lay.containers_conf.read_text()
    for line in (
        'seccomp_profile = "/etc/chutes-agent/workload-seccomp.json"',
        "default_capabilities = []",
        "default_sysctls = []",
        "pids_limit = 4096",
        'log_driver = "k8s-file"',
        "log_size_max = 67108864",
        'cgroup_manager = "cgroupfs"',
        f'hooks_dir = ["{lay.hooks_dir}"]',
    ):
        assert line in conf
    storage = lay.storage_conf.read_text()
    assert (
        f'additionalimagestores = ["{tmp_path}/run/{lay.key}/openshell/images/root",'
        f' "{tmp_path}/store/root"]' in storage
    )
    assert "/var/lib/chutes-openshell" not in storage
    hook_json = json.loads(lay.hook_json.read_text())
    assert hook_json["stages"] == ["precreate"] and hook_json["when"] == {
        "always": True
    }
    assert hook_json["hook"]["args"][1:3] == ["-I", "-B"]
    config = json.loads(lay.hook_config.read_text())
    assert set(layout.TEE_SYSFS_MASKS) <= set(config["masks"])
    assert config["tmpfs_masks"] == ["/sys/devices/pci0000:00"]
    assert (
        digests["podman_conf_sha256"]
        == hashlib.sha256(lay.containers_conf.read_bytes()).hexdigest()
    )
    assert (
        digests["gateway_config_sha256"]
        == hashlib.sha256(lay.gateway_toml.read_bytes()).hexdigest()
    )
    assert lay.gateway_toml.stat().st_mode & 0o777 == 0o600
    # The digests are a function of the files: a second render is the same.
    assert _render(tmp_path, program)[1] == digests


def test_the_gateway_toml_never_admits_an_unauthenticated_user():
    lay = layout.Layout("k", Path("/run/chutes-sandbox"))
    text = configs.gateway_toml(
        lay,
        supervisor_image="sha256:" + "a" * 64,
        runtime_image="sha256:" + "b" * 64,
        pids_max=4096,
    ).decode()
    assert "allow_unauthenticated_users = false" in text
    assert "operator_enabled = false" in text and "enabled = true" in text
    assert 'host_gateway_ip = "127.0.0.1"' in text
    assert 'image_pull_policy = "never"' in text
    assert 'uidmap = ["0:200000:65536"]' in text
    assert 'rotation = "never"' in text
    assert 'endpoint = "http://127.0.0.1:4318"' in text
    assert "additional_ca_bundle" not in text
    assert "telemetry" not in text.lower()  # the TOML has no telemetry key
    assert "sandbox_pids_limit = 4096" in text
    relay = configs.gateway_toml(
        lay, supervisor_image="x", runtime_image="y", pids_max=1, relay_ca=True
    ).decode()
    assert f'additional_ca_bundle = "{lay.relay_ca}"' in relay
    with pytest.raises(ValueError):
        configs.gateway_toml(lay, supervisor_image='x"', runtime_image="y", pids_max=1)


def test_mask_arguments_split_into_paths_and_tmpfs():
    masks, tmpfs = configs.split_masks(
        [
            "--security-opt=mask=/a:/b",
            "--mount=type=tmpfs,destination=/sys/devices/LNXSYSTM:00,ro=true,notmpcopyup",
        ]
    )
    assert masks == sorted({"/a", "/b", *layout.TEE_SYSFS_MASKS})
    assert tmpfs == ["/sys/devices/LNXSYSTM:00"]
    with pytest.raises(ValueError):
        configs.split_masks(["--privileged"])


# --- telemetry ---------------------------------------------------------------------------------


def test_the_unit_environment_must_read_back_with_telemetry_off():
    telemetry.check_unit_environment(
        'Environment=OPENSHELL_TELEMETRY_ENABLED=false PATH=/usr/bin "HOME=/run/x y"\n'
    )
    for text in (
        "Environment=PATH=/usr/bin\n",
        "Environment=OPENSHELL_TELEMETRY_ENABLED=true\n",
        "Environment=OPENSHELL_TELEMETRY_ENABLED=false OPENSHELL_TELEMETRY_ENABLED=false\n",
        "Environment=OPENSHELL_TELEMETRY_ENABLED=False\n",
        "",
        "Environment='unterminated\n",
    ):
        with pytest.raises(telemetry.TelemetryRefused):
            telemetry.check_unit_environment(text)


def test_the_process_environment_must_hold_the_setting():
    telemetry.check_process_environ(
        b"PATH=/usr/bin\0OPENSHELL_TELEMETRY_ENABLED=false\0"
    )
    with pytest.raises(telemetry.TelemetryRefused):
        telemetry.check_process_environ(b"PATH=/usr/bin\0")
    telemetry.check_container_environment(["PATH=/x"], "supervisor")
    with pytest.raises(telemetry.TelemetryRefused):
        telemetry.check_container_environment(
            ["OPENSHELL_TELEMETRY_ENABLED=1"], "supervisor"
        )
    assert telemetry.session_block(["telemetry.data.nvidia.com"]) == {
        "checked": True,
        "denied_names": ["telemetry.data.nvidia.com"],
        "enabled": False,
        "setting": "OPENSHELL_TELEMETRY_ENABLED=false",
    }


# --- the name service --------------------------------------------------------------------------

GCE_OSLOGIN = """passwd:         files cache_oslogin oslogin
group:          files cache_oslogin oslogin
shadow:         files
hosts:          files dns
"""
MEMBER = """# /etc/nsswitch.conf
passwd:         files systemd
group:          files systemd
shadow:         files systemd
gshadow:        files systemd

hosts:          files dns
networks:       files
netgroup:       nis
"""


def test_the_gce_oslogin_name_service_is_refused_and_the_members_accepted(tmp_path):
    nss.check_nsswitch(MEMBER)
    with pytest.raises(nss.MetadataSource):
        nss.check_nsswitch(GCE_OSLOGIN)
    with pytest.raises(nss.MetadataSource):
        nss.check_nsswitch("passwd: files [NOTFOUND=return] ldap\n")
    with pytest.raises(nss.MetadataSource):
        nss.check_nsswitch("hosts: files mdns4_minimal dns\n")
    nsswitch = tmp_path / "nsswitch.conf"
    nsswitch.write_text(MEMBER)
    libraries = tmp_path / "lib"
    libraries.mkdir()
    (libraries / "libnss_files.so.2").write_bytes(b"")
    nss.check(nsswitch, [libraries])
    (libraries / "libnss_oslogin.so.2").write_bytes(b"")
    with pytest.raises(nss.MetadataSource):
        nss.check(nsswitch, [libraries])


def test_the_member_images_measured_name_service_passes():
    """The 1.20.0 member image's /etc/nsswitch.conf, as recorded."""
    nss.check_nsswitch(MEMBER)
    assert "/usr/lib" in {str(path) for path in nss.LIBRARY_DIRS}


def test_glibcs_own_hesiod_module_passes_and_a_hesiod_source_refuses(tmp_path):
    """libc6 ships ``libnss_hesiod.so.2`` (and libc6-dev the ``.so`` link) in every Ubuntu
    image; it is inert unless nsswitch.conf names ``hesiod``."""
    nsswitch = tmp_path / "nsswitch.conf"
    nsswitch.write_text(MEMBER)
    libraries = tmp_path / "x86_64-linux-gnu"
    libraries.mkdir()
    for name in (
        "libnss_files.so.2",
        "libnss_dns.so.2",
        "libnss_compat.so.2",
        "libnss_hesiod.so.2",
    ):
        (libraries / name).write_bytes(b"")
    (libraries / "libnss_hesiod.so").symlink_to("libnss_hesiod.so.2")
    nss.check(nsswitch, [libraries])
    for text in (
        "passwd: files hesiod\n",
        "group: files systemd hesiod\n",
        "hosts: files hesiod dns\n",
    ):
        nsswitch.write_text(MEMBER + text)
        with pytest.raises(nss.MetadataSource):
            nss.check(nsswitch, [libraries])


# ubuntu:26.04's own /etc/nsswitch.conf (libc-bin's, read in a network-less container): the base the
# member's file comes from.
STOCK_2604 = """# /etc/nsswitch.conf
passwd:         files
group:          files
shadow:         files
gshadow:        files

hosts:          files dns
networks:       files

protocols:      db files
services:       db files
ethers:         db files
rpc:            db files

netgroup:       nis
"""


@pytest.mark.parametrize(
    "line",
    [
        "initgroups: files hesiod",
        "services: db files hesiod",
        "netgroup: hesiod",
        "protocols: db files hesiod",
        "networks: files hesiod",
        "rpc: db files hesiod",
        "ethers: db files hesiod",
        "aliases: files hesiod",
        "publickey: hesiod",
        "automount: files hesiod",
    ],
)
def test_a_hesiod_source_refuses_in_every_database(line):
    """Glibc loads ``libnss_hesiod`` for any database naming ``hesiod`` (``services``,
    ``initgroups`` measured), which answers through DNS; the module is not refused, so the source
    is, in every database line."""
    for base in (MEMBER, STOCK_2604):
        nss.check_nsswitch(base)
        with pytest.raises(nss.MetadataSource) as caught:
            nss.check_nsswitch(base + line + "\n")
        assert "hesiod" in str(caught.value)
    # A superseded duplicate line refuses too (glibc takes the last one).
    database = line.split(":")[0]
    with pytest.raises(nss.MetadataSource):
        nss.check_nsswitch(f"{line}\n{database}: files\n")


def test_initgroups_is_held_to_the_account_sources_and_netgroup_nis_passes():
    """``initgroups`` is an account lookup (``getgrouplist``): held to files and systemd. The
    stock ``netgroup: nis`` line passes (the NIS module is refused, not the source)."""
    nss.check_nsswitch(STOCK_2604)
    nss.check_nsswitch(MEMBER + "initgroups: files systemd\n")
    nss.check_nsswitch(MEMBER + "initgroups: [SUCCESS=continue] files\n")
    for line in ("initgroups: files ldap", "initgroups: files sss", "initgroups: nis"):
        with pytest.raises(nss.MetadataSource):
            nss.check_nsswitch(MEMBER + line + "\n")
    assert "netgroup" not in nss.ACCOUNT_DATABASES
    assert nss.sources(STOCK_2604)["netgroup"] == ["nis"]


@pytest.mark.parametrize(
    "module",
    [
        "libnss_oslogin.so.2",
        "libnss_cache_oslogin.so.2",
        "libnss_ldap.so.2",
        "libnss_sss.so.2",
        "libnss_nis.so.2",
        "libnss_winbind.so.2",
        "libnss_extrausers.so.2",
    ],
)
def test_every_other_network_module_still_refuses(tmp_path, module):
    nsswitch = tmp_path / "nsswitch.conf"
    nsswitch.write_text(MEMBER)
    libraries = tmp_path / "lib"
    libraries.mkdir()
    (libraries / "libnss_hesiod.so.2").write_bytes(b"")
    (libraries / module).write_bytes(b"")
    with pytest.raises(nss.MetadataSource) as caught:
        nss.check(nsswitch, [libraries])
    assert module in str(caught.value) and "hesiod" not in str(caught.value)
    assert not any("hesiod" in prefix for prefix in nss.NETWORK_MODULE_PREFIXES)


# --- the gateway client ------------------------------------------------------------------------


def test_the_cli_runs_inside_the_egress_netns_with_a_fixed_environment():
    lay = layout.Layout("k", Path("/run/chutes-sandbox"))
    cli = gateway.GatewayCli(lay, spawn=None)
    argv = cli.argv("sandbox", "list")
    assert argv[:2] == ["/usr/bin/env", "-i"]
    assert "OPENSHELL_TELEMETRY_ENABLED=false" in argv
    nsenter = argv.index("/usr/bin/nsenter")
    assert argv[nsenter + 1] == "--net=/run/netns/sbx-k"
    # Never as root: setpriv to the CLI's own user, no supplementary group, no new
    # privileges, then the CLI.
    assert argv[nsenter + 2 :] == [
        "--", "/usr/bin/setpriv", "--reuid=chutes-osh-cli", "--regid=chutes-osh-cli",
        "--clear-groups", "--no-new-privs", "--",
        str(release.binary_path("cli")), "sandbox", "list",
    ]  # fmt: skip
    assert layout.CLI_USER == "chutes-osh-cli"
    # The fixed environment only: the CLI's calls take no other name.
    assert [entry.split("=", 1)[0] for entry in argv[2:nsenter]] == list(
        cli.environment()
    )
    with pytest.raises(TypeError):
        cli.argv("sandbox", "list", env={"LD_PRELOAD": "/tmp/x.so"})
    assert set(cli.environment()) <= op.CREDENTIAL_ENV_DENIED_NAMES
    exec_argv = cli.exec_argv(
        ["sh", "-c", "id"], cwd="/sandbox", env={"A": "1"}, timeout_seconds=60
    )
    tail = exec_argv[exec_argv.index(str(release.binary_path("cli"))) + 1 :]
    assert tail == [
        "sandbox", "exec", "-n", "sbx", "--no-tty", "--no-login-shell", "--timeout", "60",
        "--workdir", "/sandbox", "--env", "A=1", "--", "sh", "-c", "id",
    ]  # fmt: skip
    certs = gateway.generate_certs_argv(lay)
    assert (
        certs[:2] == ["/usr/bin/env", "-i"]
        and "OPENSHELL_TELEMETRY_ENABLED=false" in certs
    )
    assert certs[certs.index("/usr/bin/nsenter") + 1] == "--net=/run/netns/sbx-k"
    assert gateway.memory_quantity(10 * 1024**3) == "10240Mi"
    assert gateway.memory_quantity(1000) == "1000"


def test_the_cli_reads_v019_json_and_refuses_other_shapes():
    asyncio.run(_cli_reads_v019_json())


async def _cli_reads_v019_json():
    lay = layout.Layout("k", Path("/run/chutes-sandbox"))
    outputs = []

    class Process:
        def __init__(self, stdout, rc=0):
            self.stdout, self.returncode = stdout, rc

        async def communicate(self, data):
            return self.stdout, b""

        def kill(self):
            pass

        async def wait(self):
            return self.returncode

    async def spawn(argv):
        return Process(outputs.pop(0))

    cli = gateway.GatewayCli(lay, spawn)
    outputs.append(
        json.dumps(
            {
                "sandboxes": [{"name": "sbx", "phase": "Ready", "id": "x"}],
                "next_page_token": "",
            }
        ).encode()
    )
    assert (await cli.sandbox())["phase"] == "Ready"
    outputs.append(
        json.dumps({"sandboxes": [{"name": "sbx"}, {"name": "other"}]}).encode()
    )
    with pytest.raises(gateway.GatewayError):
        await cli.sandbox()
    outputs.append(
        json.dumps(
            {
                "revisions": [
                    {"version": 2, "hash": "h2", "status": "loaded"},
                    {"version": 1, "hash": "h1", "status": "superseded"},
                ]
            }
        ).encode()
    )
    assert (await cli.loaded())["version"] == 2
    outputs.append(json.dumps({"revisions": [{"hash": "h"}]}).encode())
    with pytest.raises(gateway.GatewayError):
        await cli.revisions()


# --- a provider in effect for the workload ---------------------------------------


def _provider_status(**changes) -> dict:
    """``sandbox provider status sbx run-relay --wait -o json`` as v0.1.10 prints a ready one
    (``provider_readiness::status_json``; no credential material in it)."""
    desired = {
        "sandbox_id": "s-1", "sandbox": "sbx", "attachment_epoch": "e-1",
        "provider_id": "p-1", "provider_resource_version": "2",
        "provider_env_revision": "7", "config_revision": "3", "policy_hash": "h" * 64,
    }  # fmt: skip
    observed = {
        "session_id": "sess", "sequence": "4", "attachment_epoch": "e-1",
        "provider_env_revision": "7", "config_revision": "3", "policy_hash": "h" * 64,
        "credentials_installed": True, "policy_active": True,
        "launch_environment_installed": True, "process_instance_id": "proc",
        "reason": "unspecified",
    }  # fmt: skip
    target = {
        "receipt": {
            "receipt_id": "5f0c6a52-6d3e-4e0a-9f0e-0b8f2d1c7a11", "mutation_id": "m-1",
            "provider": "run-relay", "workspace": "default", "kind": "observe",
            "desired": desired, "persisted_time": "2026-11-28T04:50:01.250Z",
        },
        "state": "ready", "reason": "unspecified", "observed": observed,
        "network_instance_id": "n-1", "observed_time": "2026-11-28T04:50:03.000Z",
        "evaluated_time": "2026-11-28T04:50:03.010Z", "wait_outcome": "complete",
    }  # fmt: skip
    for path, value in changes.items():
        where = target
        *parents, leaf = path.split(".")
        for parent in parents:
            where = where[parent]
        where[leaf] = value
    return {"mutation_id": "m-1", "targets": [target]}


def test_a_provider_is_in_effect_only_on_openshells_ready_report():
    assert gateway.provider_ready(_provider_status(), "run-relay") is True
    for change in (
        {"state": "pending"},
        {"wait_outcome": "timed_out"},
        {"observed.launch_environment_installed": False},
        {"observed.credentials_installed": False},
        {"observed.policy_active": False},
        {"observed.provider_env_revision": "6"},
        {"observed.config_revision": "2"},
        {"observed.attachment_epoch": "e-0"},
        {"observed.policy_hash": "g" * 64},
        {"receipt.provider": "other"},
        {"receipt.desired.sandbox": "other"},
        {"observed": None},
    ):
        assert gateway.provider_ready(_provider_status(**change), "run-relay") is False
    two = _provider_status()
    two["targets"].append(two["targets"][0])
    for document in (two, {"targets": []}, [], None, {"mutation_id": "m"}):
        assert gateway.provider_ready(document, "run-relay") is False
        assert gateway.provider_superseded(document, "run-relay") is False
    superseded = _provider_status(state="superseded", wait_outcome="terminal")
    assert gateway.provider_superseded(superseded, "run-relay") is True
    assert gateway.provider_superseded(superseded, "other") is False
    assert gateway.provider_superseded(_provider_status(), "run-relay") is False


def test_the_readiness_wait_is_the_clis_status_wait_with_no_value_in_it():
    asyncio.run(_provider_in_effect())


async def _provider_in_effect():
    lay = layout.Layout("k", Path("/run/chutes-sandbox"))
    calls = []

    class Process:
        def __init__(self, stdout, rc):
            self.stdout, self.returncode = stdout, rc

        async def communicate(self, data):
            return self.stdout, b""

    pending = _provider_status(state="pending", wait_outcome="timed_out")
    superseded = _provider_status(state="superseded", wait_outcome="terminal")
    answers = [
        (json.dumps(_provider_status()).encode(), 0),
        (json.dumps(pending).encode(), 1),
        (b"not json", 0),
        # A ready document with a failing exit is not ready.
        (json.dumps(_provider_status()).encode(), 1),
        # The saved state changed during the wait: asked again by the caller.
        (json.dumps(superseded).encode(), 1),
        (json.dumps(_provider_status(**{"receipt.provider": "other"})).encode(), 0),
    ]

    async def spawn(argv):
        calls.append(list(argv))
        return Process(*answers.pop(0))

    cli = gateway.GatewayCli(lay, spawn)
    bounds = []
    run = cli.run

    async def recorded_run(*arguments, timeout=60):
        bounds.append(timeout)
        return await run(*arguments, timeout=timeout)

    cli.run = recorded_run
    assert await cli.provider_in_effect("run-relay", 37) == gateway.PROVIDER_READY
    assert await cli.provider_in_effect("run-relay", 37) == gateway.PROVIDER_NOT_READY
    assert await cli.provider_in_effect("run-relay", 37) == gateway.PROVIDER_NOT_READY
    assert await cli.provider_in_effect("run-relay", 37) == gateway.PROVIDER_NOT_READY
    assert await cli.provider_in_effect("run-relay", 37) == gateway.PROVIDER_SUPERSEDED
    assert await cli.provider_in_effect("run-relay", 37) == gateway.PROVIDER_NOT_READY
    # The CLI's process is killed 5 s past its own --timeout.
    assert bounds == [37 + 5] * 6
    argv = calls[0]
    tail = argv[argv.index(str(release.binary_path("cli"))) + 1 :]
    assert tail == [
        "sandbox", "provider", "status", "sbx", "run-relay",
        "--wait", "--timeout", "37", "-o", "json",
    ]  # fmt: skip
    # The fixed environment only: no credential, no value of any kind.
    assert [entry.split("=", 1)[0] for entry in argv[2 : argv.index("/usr/bin/nsenter")]] == [
        "PATH", "LANG", "HOME", "XDG_CONFIG_HOME", "NO_COLOR", "OPENSHELL_TELEMETRY_ENABLED",
    ]  # fmt: skip
