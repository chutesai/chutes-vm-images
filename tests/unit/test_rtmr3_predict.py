import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "guest-tools/scripts/rtmr3-predict.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("rtmr3_predict_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


rtmr3_predict = _load_script()


@pytest.mark.parametrize("gpu", [False, True])
def test_owner_measurement_constructs_with_final_masks_and_binds_application(
    tmp_path, gpu
):
    guest = REPO_ROOT / "ansible/guest"
    role = yaml.safe_load((guest / "roles/chutes-vm-guest/tasks/main.yml").read_text())
    masked = {
        "/etc/systemd/system/" + name
        for task in role
        if task["name"].startswith("Mask ")
        for name in task["loop"]
        if gpu or not task.get("when")
    }
    if gpu:
        source = guest / "roles/rtmr3-measure/files/tdx-measure-gpu-byovm.json"
        manifest = json.loads(source.read_text())
        directories = {
            "/opt/chutes-agent/chutes_agent",
            "/opt/chutes-nvevidence/chutes_nvevidence",
            "/opt/chutes-guest/src",
            "/etc/chutes-vm",
            "/etc/systemd/system/chutes-vm-guest.service.d",
            "/etc/systemd/system/chutes-vm-boot-gate.service.d",
            "/etc/systemd/system/chutes-config-volume.service.d",
            "/opt/application",
            "/opt/chutes-provision",
            "/opt/chutes-vm-guest/chutes_vm_guest",
        }
        for name in manifest["shared"] + manifest["platform"]:
            path = tmp_path / name.lstrip("/")
            if name in directories:
                path = path / "fixture"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        config = tmp_path / "etc/chutes-gpu/rtmr3-paths.json"
        config.write_text(source.read_text())
    else:
        (tmp_path / "etc").mkdir()
        (tmp_path / "etc/tdx-measure.conf").write_text(
            "/etc/systemd/system\n/opt/application\n"
        )
    for name in masked:
        path = tmp_path / name.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to("/dev/null")
    application = tmp_path / "opt/application/run"
    application.parent.mkdir(parents=True, exist_ok=True)
    application.write_bytes(b"first immutable application")
    options = {"management_mode": "platform"} if gpu else {}
    original = rtmr3_predict.predict_rtmr3(tmp_path, "ab" * 32, **options)
    assert len(original) == 96
    application.write_bytes(b"second immutable application")
    assert rtmr3_predict.predict_rtmr3(tmp_path, "ab" * 32, **options) != original


def test_predict_rtmr3_matches_file_and_verity_extend_chain(tmp_path):
    (tmp_path / "etc").mkdir()
    (tmp_path / "usr/local/bin").mkdir(parents=True)
    (tmp_path / "etc/tdx-measure.conf").write_text(
        "/usr/local/bin/alpha\n/usr/local/bin/beta\n"
    )
    (tmp_path / "usr/local/bin/alpha").write_bytes(b"alpha")
    (tmp_path / "usr/local/bin/beta").write_bytes(b"beta")
    root_hash = "ab" * 32

    expected = bytes(48)
    for payload in (b"alpha", b"beta"):
        expected = hashlib.sha384(expected + hashlib.sha384(payload).digest()).digest()
    expected = (
        hashlib.sha384(expected + hashlib.sha384(root_hash.encode()).digest())
        .hexdigest()
        .upper()
    )

    assert rtmr3_predict.predict_rtmr3(tmp_path, root_hash) == expected


def test_dual_mode_manifest_selects_exact_mode_specific_chain(tmp_path):
    config = tmp_path / "etc/chutes-gpu"
    config.mkdir(parents=True)
    shared = tmp_path / "opt/shared"
    platform = tmp_path / "opt/platform"
    miner = tmp_path / "opt/miner"
    for path, payload in (
        (shared, b"shared"),
        (platform, b"platform"),
        (miner, b"miner"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    (config / "rtmr3-paths.json").write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-rtmr3-path-manifest",
                "version": 1,
                "shared": ["/opt/shared"],
                "platform": ["/opt/platform"],
                "miner": ["/opt/miner"],
            }
        )
    )

    platform_value = rtmr3_predict.predict_rtmr3(
        tmp_path, "ab" * 32, management_mode="platform"
    )
    miner_value = rtmr3_predict.predict_rtmr3(
        tmp_path, "ab" * 32, management_mode="miner"
    )

    assert platform_value != miner_value
    with pytest.raises(ValueError, match="management-mode"):
        rtmr3_predict.predict_rtmr3(tmp_path, "ab" * 32)


def test_dual_mode_manifest_fails_when_one_required_file_is_missing(tmp_path):
    config = tmp_path / "etc/chutes-gpu"
    config.mkdir(parents=True)
    shared = tmp_path / "opt/shared"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"shared")
    (config / "rtmr3-paths.json").write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-rtmr3-path-manifest",
                "version": 1,
                "shared": ["/opt/shared"],
                "platform": ["/opt/missing"],
                "miner": ["/opt/shared-miner"],
            }
        )
    )

    with pytest.raises(ValueError, match="missing"):
        rtmr3_predict.predict_rtmr3(tmp_path, "ab" * 32, management_mode="platform")


def test_platform_only_manifest_admits_only_the_platform_mode(tmp_path):
    config = tmp_path / "etc/chutes-gpu"
    config.mkdir(parents=True)
    shared = tmp_path / "opt/shared"
    platform = tmp_path / "opt/platform"
    for path, payload in ((shared, b"shared"), (platform, b"platform")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    (config / "rtmr3-paths.json").write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-rtmr3-path-manifest",
                "version": 2,
                "shared": ["/opt/shared"],
                "platform": ["/opt/platform"],
            }
        )
    )

    # Files extend in sorted root-relative order: /opt/platform, /opt/shared.
    expected = bytes(48)
    for payload in (b"platform", b"shared"):
        expected = hashlib.sha384(expected + hashlib.sha384(payload).digest()).digest()
    expected = (
        hashlib.sha384(expected + hashlib.sha384(("ab" * 32).encode()).digest())
        .hexdigest()
        .upper()
    )
    assert (
        rtmr3_predict.predict_rtmr3(tmp_path, "ab" * 32, management_mode="platform")
        == expected
    )

    with pytest.raises(ValueError, match="admits only"):
        rtmr3_predict.predict_rtmr3(tmp_path, "ab" * 32, management_mode="miner")
    with pytest.raises(ValueError, match="admits only"):
        rtmr3_predict.predict_rtmr3(tmp_path, "ab" * 32)


def test_platform_manifest_with_a_miner_list_is_not_canonical(tmp_path):
    config = tmp_path / "etc/chutes-gpu"
    config.mkdir(parents=True)
    shared = tmp_path / "opt/shared"
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"shared")
    (config / "rtmr3-paths.json").write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-rtmr3-path-manifest",
                "version": 2,
                "shared": ["/opt/shared"],
                "platform": [],
                "miner": [],
            }
        )
    )

    with pytest.raises(ValueError, match="not canonical"):
        rtmr3_predict.predict_rtmr3(tmp_path, "ab" * 32, management_mode="platform")


def test_overlapping_measured_paths_extend_each_file_once(tmp_path):
    config = tmp_path / "etc/chutes-gpu"
    measured = tmp_path / "opt/measured"
    config.mkdir(parents=True)
    measured.mkdir(parents=True)
    (measured / "one").write_bytes(b"one")
    (measured / "two").write_bytes(b"two")
    (config / "rtmr3-paths.json").write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-rtmr3-path-manifest",
                "version": 1,
                "shared": ["/opt/measured", "/opt/measured/one"],
                "platform": ["/opt/measured/two"],
                "miner": ["/opt/measured/two"],
            }
        )
    )
    paths, strict = rtmr3_predict._configured_paths(tmp_path, "platform")
    entries = rtmr3_predict._collect_entries(tmp_path, paths, strict=strict)
    assert [name for name, _path in entries] == [
        "/opt/measured/one",
        "/opt/measured/two",
    ]


@pytest.mark.parametrize(
    "root_hash",
    ["", "ab" * 31, "ab" * 33, "zz" * 32, " " + "ab" * 32, "ab" * 32 + " " + "cd" * 32],
)
def test_predict_rtmr3_requires_exactly_one_64_hex_verity_root_hash(
    tmp_path, root_hash
):
    """The runtime extender binds exactly one 64-hex ``verity.roothash``, and so does the
    predictor: a chain without a root hash is refused.
    """
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc/tdx-measure.conf").write_text("/etc/passwd\n")
    (tmp_path / "etc/passwd").write_bytes(b"root")
    with pytest.raises(ValueError, match="exactly 64 hex digits"):
        rtmr3_predict.predict_rtmr3(tmp_path, root_hash)
    assert rtmr3_predict.main(["rtmr3-predict.py", str(tmp_path), root_hash]) == 1
    with pytest.raises(SystemExit) as missing:
        rtmr3_predict.main(["rtmr3-predict.py", str(tmp_path)])
    assert missing.value.code == 2


def test_predict_rtmr3_binds_the_root_hash_in_lower_case_like_the_extender(tmp_path):
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc/tdx-measure.conf").write_text("/etc/passwd\n")
    (tmp_path / "etc/passwd").write_bytes(b"root")
    assert rtmr3_predict.predict_rtmr3(
        tmp_path, "AB" * 32
    ) == rtmr3_predict.predict_rtmr3(tmp_path, "ab" * 32)
