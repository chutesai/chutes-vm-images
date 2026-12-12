import hashlib
import importlib.util
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ROLE_FILES = ROOT / "ansible/guest/roles/rtmr3-measure/files"


def _load(name: str, filename: str):
    loader = SourceFileLoader(name, str(ROLE_FILES / filename))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_direct_verifier_excludes_post_measurement_ssh_host_keys(tmp_path, monkeypatch):
    module = _load("test_verify_access_config", "verify-access-config")
    cmdline = tmp_path / "cmdline"
    cmdline.write_text(f"verity.roothash={'a' * 64} ro")
    monkeypatch.setattr(module, "CMDLINE", cmdline)

    assert module._exclude_post_measurement_file(Path("/etc/ssh/ssh_host_ed25519_key"))
    assert not module._exclude_post_measurement_file(Path("/etc/ssh/sshd_config"))


@pytest.mark.parametrize(
    "cmdline_text",
    [
        "root=/dev/vda1 ro",
        f"verity.roothash={'a' * 64} verity.roothash={'b' * 64} ro",
        f"verity.roothash={'a' * 63} ro",
        "verity.roothash= ro",
    ],
)
def test_cpu_verifier_requires_exactly_one_verity_roothash(
    tmp_path, monkeypatch, cmdline_text
):
    """Every image that ships the tool boots a verity root whose runtime extender binds exactly
    one 64-hex ``verity.roothash``; the replay refuses any other command line and ``main`` exits 2
    without reading a quote.
    """
    module = _load("test_verify_access_config_roothash", "verify-access-config")
    cmdline = tmp_path / "cmdline"
    cmdline.write_text(cmdline_text)
    measured = tmp_path / "measured"
    measured.write_bytes(b"measured")
    monkeypatch.setattr(module, "CMDLINE", cmdline)

    with pytest.raises(RuntimeError, match="one SHA-256 verity.roothash"):
        module.compute_expected_rtmr3([str(measured)])

    conf = tmp_path / "tdx-measure.conf"
    conf.write_text(f"{measured}\n")
    monkeypatch.setattr(module, "MEASURE_CONF", conf)
    for name in (
        "display_session_info",
        "display_ssh_keys",
        "display_sshd_config",
        "display_pam_sshd",
        "display_users",
        "display_shadow_status",
        "display_sudoers",
    ):
        monkeypatch.setattr(module, name, lambda: None)
    monkeypatch.setattr(module, "display_console_access", lambda: True)

    def no_quote():
        raise AssertionError("the live quote was read after a refused replay")

    monkeypatch.setattr(module, "get_live_rtmr3", no_quote)
    assert module.main() == 2


def test_cpu_verifier_binds_the_one_verity_roothash_after_the_file_chain(
    tmp_path, monkeypatch
):
    module = _load("test_verify_access_config_chain", "verify-access-config")
    cmdline = tmp_path / "cmdline"
    cmdline.write_text(f"root=/dev/mapper/verity-root verity.roothash={'AB' * 32} ro")
    measured = tmp_path / "measured"
    measured.write_bytes(b"measured")
    monkeypatch.setattr(module, "CMDLINE", cmdline)

    expected = hashlib.sha384(bytes(48) + hashlib.sha384(b"measured").digest()).digest()
    expected = hashlib.sha384(
        expected + hashlib.sha384(("ab" * 32).encode("ascii")).digest()
    ).digest()
    assert module.compute_expected_rtmr3([str(measured)]) == expected


def test_cpu_verifier_walks_the_configured_paths_as_the_runtime_extender(
    tmp_path, monkeypatch
):
    """Outside strict mode the runtime extender skips
    a symlinked configured path before any walk and measures a file reached through two
    configured paths once (``configured_files``); the replay's file set is the extender's,
    so a symlinked directory entry cannot fail a correct image."""
    verifier = _load("test_verify_access_config_walk", "verify-access-config")
    extender = _load("test_rtmr3_extend_runtime_walk", "rtmr3-extend-runtime")
    real = tmp_path / "real"
    (real / "sub").mkdir(parents=True)
    (real / "a.conf").write_text("a")
    (real / "sub" / "b.conf").write_text("b")
    lone = tmp_path / "lone.conf"
    lone.write_text("lone")
    (tmp_path / "linked-dir").symlink_to(real, target_is_directory=True)
    (tmp_path / "linked-file").symlink_to(lone)
    configured = [
        tmp_path / "linked-dir",
        real,
        real / "a.conf",
        tmp_path / "linked-file",
        lone,
    ]
    conf = tmp_path / "tdx-measure.conf"
    conf.write_text("".join(f"{path}\n" for path in configured))
    monkeypatch.setattr(extender, "CONF", conf)
    monkeypatch.setattr(extender, "GPU_MANIFEST", tmp_path / "absent.json")

    expected = [str(path) for path in extender.configured_files()]
    assert expected == sorted(
        [str(lone), str(real / "a.conf"), str(real / "sub" / "b.conf")]
    )
    assert verifier.collect_files(verifier.load_measure_paths(conf)) == expected


@pytest.mark.parametrize("cmdline_text", ["root=/dev/vda1 ro", None])
def test_verifier_excludes_ssh_host_keys_whatever_the_command_line_carries(
    tmp_path, monkeypatch, cmdline_text
):
    """The SSH host keys stay out of the replayed file set with or without a root hash."""
    module = _load("test_verify_access_config_hostkeys", "verify-access-config")
    cmdline = tmp_path / "cmdline"
    if cmdline_text is not None:
        cmdline.write_text(cmdline_text)
    monkeypatch.setattr(module, "CMDLINE", cmdline)  # absent file: never read

    assert module._exclude_post_measurement_file(Path("/etc/ssh/ssh_host_ed25519_key"))
    assert module._exclude_post_measurement_file(Path("/etc/ssh/ssh_host_rsa_key.pub"))
    assert not module._exclude_post_measurement_file(Path("/etc/ssh/sshd_config"))
    assert not module._exclude_post_measurement_file(Path("/root/ssh_host_x"))
