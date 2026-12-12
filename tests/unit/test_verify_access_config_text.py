"""``verify-access-config`` and the guide say what the code does.

The tool's RTMR3 comes from a locally generated, unverified quote, so its PASS is an in-guest
consistency check; hardware-rooted verification requires chutes-attest. The document checks match
over whitespace-normalised text, so a phrase split across lines still matches.
"""

import importlib.util
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "ansible/guest/roles/rtmr3-measure/files/verify-access-config"
GUIDE = ROOT / "docs/tee-gpu-vm-guide.md"
ACCESS_DOC = ROOT / "docs/verify-access-config.md"
ROOT_HASH = "c" * 64


def _load(name: str):
    loader = SourceFileLoader(name, str(TOOL))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _normalised(text: str) -> str:
    return " ".join(text.split())


def test_console_section_reads_the_live_kernel_command_line(
    tmp_path, monkeypatch, capsys
):
    module = _load("verify_access_config_console")
    cmdline = tmp_path / "cmdline"
    cmdline.write_text(
        f"root=/dev/mapper/verity-root verity.roothash={ROOT_HASH} "
        "systemd.mask=serial-getty@ttyS0.service\n"
    )
    monkeypatch.setattr(module, "CMDLINE", cmdline)
    calls = []

    def systemctl(argv, **_kwargs):
        calls.append(argv)
        state = "masked" if argv[1] == "is-enabled" else "inactive"
        return SimpleNamespace(stdout=f"{state}\n", returncode=0)

    monkeypatch.setattr(module.subprocess, "run", systemctl)
    assert module.display_console_access() is True
    out = capsys.readouterr().out
    assert f"Kernel command line ({cmdline}): root=/dev/mapper/verity-root" in out
    assert "kernel cmdline: systemd.mask=serial-getty@ttyS0.service" in out
    assert all(call[0] == "systemctl" for call in calls)


def test_console_section_warns_when_the_live_command_line_masks_nothing(
    tmp_path, monkeypatch, capsys
):
    module = _load("verify_access_config_console_nomask")
    cmdline = tmp_path / "cmdline"
    cmdline.write_text(f"verity.roothash={ROOT_HASH} ro\n")
    monkeypatch.setattr(module, "CMDLINE", cmdline)
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda argv, **_kwargs: SimpleNamespace(stdout="masked\n", returncode=0),
    )
    module.display_console_access()
    out = capsys.readouterr().out
    assert "the running kernel command line has no systemd.mask= entries" in out


def test_grub_defaults_are_informational_only():
    source = TOOL.read_text()
    body = source[
        source.index("def display_console_access") : source.index(
            "def display_pam_sshd"
        )
    ]
    assert "CMDLINE.read_text()" in body
    assert "(informational only)" in body
    assert "direct-boot TDs never read it" in body
    # /etc/default/grub does not decide the kernel-level masking verdict.
    grub_part = body[
        body.index('grub = Path("/etc/default/grub")') : body.index("Service state")
    ]
    assert "_ok(" not in grub_part and "_warn(" not in grub_part


def _passing_main(module, tmp_path, monkeypatch):
    measured = tmp_path / "measured"
    measured.write_bytes(b"measured")
    conf = tmp_path / "tdx-measure.conf"
    conf.write_text(f"{measured}\n")
    cmdline = tmp_path / "cmdline"
    cmdline.write_text(f"verity.roothash={ROOT_HASH} ro\n")
    monkeypatch.setattr(module, "MEASURE_CONF", conf)
    monkeypatch.setattr(module, "CMDLINE", cmdline)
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
    expected = module.compute_expected_rtmr3([str(measured)])
    monkeypatch.setattr(module, "get_live_rtmr3", lambda: expected)


def test_pass_is_an_in_guest_consistency_check_pointing_to_chutes_attest(
    tmp_path, monkeypatch, capsys
):
    module = _load("verify_access_config_pass")
    _passing_main(module, tmp_path, monkeypatch)
    assert module.main() == 0
    out = _normalised(capsys.readouterr().out)
    assert (
        "PASS — Filesystem state matches the RTMR3 replay computed in this guest — "
        "an in-guest consistency check; hardware-rooted verification requires "
        "chutes-attest against the validator's pinned measurements."
    ) in out
    assert "No offline tampering detected" not in out
    assert "locally generated, unverified TDX quote" in out
    doc = _normalised(module.__doc__)
    assert (
        "0 PASS — filesystem state matches the RTMR3 replay computed in this guest "
        "(in-guest consistency check)"
    ) in doc
    assert "chutes-attest" in doc


def test_live_rtmr3_is_documented_as_unverified_local_evidence():
    module = _load("verify_access_config_doc")
    doc = _normalised(module.get_live_rtmr3.__doc__)
    assert "generated locally in this guest and is NOT verified here" in doc
    assert "chutes-attest" in doc


@pytest.mark.parametrize(
    "phrase",
    [
        "during initramfs at every boot",
        "embedded in the initramfs at build time",
        "initramfs used at boot",
        "No offline modification has occurred",
        "hardware-backed guarantee",
        "GRUB cmdline masking",
    ],
)
def test_guide_makes_none_of_the_false_claims(phrase):
    for path in (GUIDE, ACCESS_DOC):
        assert phrase not in _normalised(path.read_text()), path.name


def test_guide_describes_the_runtime_extension_scope_and_pass():
    section = _normalised(ACCESS_DOC.read_text())
    assert section.startswith("# Access configuration verification ")
    for required in (
        "`verify-access-config` ships only on CPU TDX images",
        "the bare-metal TDX chute and storage guests, the Google Cloud TDX image, "
        "the stage-0 TDX images and the CPU BYOVM TDX images",
        "`rtmr3-extend.service` runs `rtmr3-extend-runtime`",
        "the one `verity.roothash` on the kernel command line",
        "There is no initramfs stage",
        "`/proc/cmdline`",
        "informational only",
        "This is an in-guest consistency check",
        "Hardware-rooted verification requires `chutes-attest` against the validator's "
        "pinned measurements",
    ):
        assert required in section, required


def test_guide_states_which_tools_the_images_carry():
    """The note before the guide's first section states that a GPU guest offers no root login
    over SSH and links the access-configuration document; the guide has no section on the retired
    tools.
    """
    raw = GUIDE.read_text()
    text = _normalised(raw)
    note = text[: text.index("## ")]
    assert "A GPU guest offers no root login over SSH." in note
    assert "(verify-access-config.md)" in note
    for heading in (
        "## Connecting",
        "## Attestation",
        "## Storage encryption",
        "## Network transparency",
    ):
        assert f"\n{heading}\n" not in raw, heading
    assert "You will land directly as `root`" not in text
