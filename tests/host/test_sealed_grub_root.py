"""No class's sealed ``grub.cfg`` names the build host's loop device.

``update-grub`` with ``GRUB_DISABLE_LINUX_UUID=true`` writes ``root=/dev/loop<N>p1``, so the BOOT
partition's bytes would depend on the build host. Every class rewrites each entry to
``/dev/mapper/verity-root`` and a seal step refuses ``/dev/loop`` anywhere in the sealed file. The
role's tasks run in bash, rendered through a test-local Jinja shim, over a synthetic ``/boot``.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
DM_VERITY = GUEST / "roles/dm-verity/tasks/main.yml"
PROVIDER_TASK = "Determine TEE provider for boot/measurement handling"
EXPORT_PREFIX = "Export direct-boot artifacts"
REWRITE_PREFIX = "Point every grub linux entry"
GCP_RENDER_PREFIX = "Render the static GCP grub.cfg"
GCP_INSTALL_PREFIX = "Install the static GCP grub.cfg"
REFUSAL_TASK = "Refuse a build-host loop device in the sealed grub.cfg (every class)"
RECONSTRUCT_PREFIX = "Reconstruct the final boot filesystem"
ROOTHASH = "5e" * 32
HARDENING = "panic=1 systemd.import_credentials=no systemd.ssh_auto=no"
MANAGED_PAIR = "lockdown=integrity module.sig_enforce=1"
ROOT_FS_UUID = "2f0a6c1e-7d4b-4c55-9a8e-3b1f6e0d9c21"
BOOT_FS_UUID = "8c3d1a90-55e2-4f17-b6a4-0e9d2c7b1f38"
# Every class (inventory) and an owner (BYOVM) build of each bare-metal SEV-SNP family.
CLASSES = {
    **{
        path.name[len("inventory.") : -len(".yml")]: (path.name, {})
        for path in sorted(GUEST.glob("inventory.*.yml"))
    },
    "snp-owner": ("inventory.snp.yml", {"chutes_byovm": True}),
    "gpu-snp-owner": ("inventory.snp-vms-gpu.yml", {"chutes_byovm": True}),
}
BARE_METAL_SNP = ("snp", "storage-snp", "snp-vms-gpu", "snp-owner", "gpu-snp-owner")


def _flatten(tasks):
    for task in tasks:
        yield task
        for field in ("block", "rescue", "always"):
            yield from _flatten(task.get(field, []))


def _tasks() -> list[dict]:
    return list(_flatten(yaml.safe_load(DM_VERITY.read_text())))


def _task(prefix: str) -> dict:
    (task,) = [task for task in _tasks() if task.get("name", "").startswith(prefix)]
    return task


def _environment() -> Environment:
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = lambda value: (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"true", "yes", "1", "on"}
    )
    environment.filters["quote"] = lambda value: shlex.quote(str(value))
    return environment


def _render(template: str, variables: dict) -> str:
    for block in re.findall(r"\{\{.*?\}\}|\{%.*?%\}", template, re.S):
        assert "\\" not in block, block
    rendered = _environment().from_string(template).render(**variables)
    assert "{{" not in rendered and "{%" not in rendered
    return rendered


def _native(template: str, variables: dict):
    """A single-expression template's native value, as Ansible's templating keeps it."""

    body = re.fullmatch(r"\s*\{\{(.*)\}\}\s*", template, re.S)
    assert body is not None, template
    return _environment().compile_expression(body.group(1))(**variables)


def _class_variables(kind: str, boot: Path) -> dict:
    inventory, overrides = CLASSES[kind]
    variables = dict(yaml.safe_load((GUEST / inventory).read_text())["all"]["vars"])
    variables.update(overrides)
    facts = _task(PROVIDER_TASK)["ansible.builtin.set_fact"]
    for name in ("dmv_is_snp", "dmv_snp_gcp"):
        variables[name] = _native(facts[name], variables)
    variables.update(verity_boot_mount=str(boot), verity_root_hash=ROOTHASH)
    return variables


def _runs(task: dict, variables: dict) -> bool:
    conditions = task.get("when", [])
    if isinstance(conditions, str):
        conditions = [conditions]
    return all(
        bool(_environment().compile_expression(condition)(**variables))
        for condition in conditions
    )


def _stock_grub_cfg(loop: str, release: str = "7.0.0-30-generic") -> str:
    """What ``update-grub`` writes in the build chroot: ``root=`` names the loop partition the
    build host attached (``GRUB_DISABLE_LINUX_UUID=true``), the boot filesystem is found by UUID
    (no ``set root``/search hint: GRUB has no BIOS, EFI or bare-metal name for a loop device).
    """

    linux = f"/vmlinuz-{release} root=/dev/{loop}p1 ro  console=tty1 console=ttyS0 ro"
    access = (
        "\tinsmod part_gpt\n\tinsmod ext2\n"
        f"\tsearch --no-floppy --fs-uuid --set=root {BOOT_FS_UUID}\n"
    )
    entry = (
        "{indent}menuentry '{title}' --class ubuntu --class gnu-linux --class gnu --class os "
        "$menuentry_id_option 'gnulinux-{id}-{uuid}' {{\n"
        "{indent}\trecordfail\n{indent}\tload_video\n{indent}\tinsmod gzio\n"
        "{access}"
        "{indent}\tlinux\t{linux}{extra}\n{indent}\tinitrd\t/initrd.img-{release}\n{indent}}}\n"
    )
    return (
        "#\n# DO NOT EDIT THIS FILE\n#\n### BEGIN /etc/grub.d/00_header ###\n"
        "if [ -s $prefix/grubenv ]; then\n  set have_grubenv=true\n  load_env\nfi\n"
        "### END /etc/grub.d/00_header ###\n\n### BEGIN /etc/grub.d/10_linux ###\n"
        + entry.format(
            indent="",
            title="Ubuntu",
            id="simple",
            uuid=ROOT_FS_UUID,
            access=access,
            linux=linux,
            extra="",
            release=release,
        )
        + f"submenu 'Advanced options for Ubuntu' $menuentry_id_option 'gnulinux-advanced-{ROOT_FS_UUID}' {{\n"
        + entry.format(
            indent="\t",
            title=f"Ubuntu, with Linux {release}",
            id=f"{release}-advanced",
            uuid=ROOT_FS_UUID,
            access=access.replace("\t", "\t\t"),
            linux=linux,
            extra="",
            release=release,
        )
        + entry.format(
            indent="\t",
            title=f"Ubuntu, with Linux {release} (recovery mode)",
            id=f"{release}-recovery",
            uuid=ROOT_FS_UUID,
            access=access.replace("\t", "\t\t"),
            linux=f"/vmlinuz-{release} root=/dev/{loop}p1 ro recovery nomodeset dis_ucode_ldr",
            extra=" ",
            release=release,
        )
        + "}\n### END /etc/grub.d/10_linux ###\n"
    )


def _boot(tmp_path: Path, grub_cfg: str) -> Path:
    boot = tmp_path / "boot"
    (boot / "grub").mkdir(parents=True)
    (boot / "grub/grub.cfg").write_text(grub_cfg)
    return boot


def _run(
    task: dict, variables: dict, tmp_path: Path, path: str = "/usr/bin:/bin"
) -> subprocess.CompletedProcess:
    module = task["ansible.builtin.shell"]
    script = module["cmd"] if isinstance(module, dict) else module
    return subprocess.run(
        ["bash", "-c", _render(script, variables)],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": path, "TMPDIR": str(tmp_path), "LC_ALL": "C"},
    )


def _sealed_grub_cfg(tmp_path: Path, kind: str, loop: str) -> tuple[str, str]:
    """Every grub.cfg step a class runs before /boot is reconstructed, short of the GCP static
    file: (the sealed grub.cfg, the refusal's stdout)."""

    boot = _boot(tmp_path / loop, _stock_grub_cfg(loop))
    variables = _class_variables(kind, boot)
    rewrite = _task(REWRITE_PREFIX)
    assert _runs(rewrite, variables), kind
    result = _run(rewrite, variables, tmp_path)
    assert result.returncode == 0, result.stderr
    refusal = _task(REFUSAL_TASK)
    assert _runs(refusal, variables), kind
    refused = _run(refusal, variables, tmp_path)
    assert refused.returncode == 0, refused.stderr
    return (boot / "grub/grub.cfg").read_text(), refused.stdout


@pytest.mark.parametrize("kind", sorted(CLASSES))
def test_every_class_writes_the_verity_root_into_its_grub_cfg(tmp_path, kind):
    sealed, refused = _sealed_grub_cfg(tmp_path, kind, "loop3")
    variables = _class_variables(kind, tmp_path)
    managed = (
        f" {MANAGED_PAIR}"
        if variables.get("cpu_only") is True and not variables.get("chutes_byovm")
        else ""
    )
    expected = f"root=/dev/mapper/verity-root verity.roothash={ROOTHASH} fastboot {HARDENING}{managed}"
    linux = [line for line in sealed.splitlines() if line.lstrip().startswith("linux")]
    assert len(linux) == 3
    for line in linux:
        assert line.split(None, 2)[2].startswith(expected + " "), line
        assert line.count("root=") == 1
    assert "/dev/loop" not in sealed
    assert "names no build-host loop device" in refused


@pytest.mark.parametrize("kind", sorted(CLASSES))
def test_the_sealed_grub_cfg_does_not_depend_on_the_build_hosts_loop_device(
    tmp_path, kind
):
    """Two build hosts that attach the raw image at different loop devices seal the same
    grub.cfg bytes."""

    loop3, _ = _sealed_grub_cfg(tmp_path, kind, "loop3")
    loop4, _ = _sealed_grub_cfg(tmp_path, kind, "loop4")
    assert loop3 == loop4


@pytest.mark.parametrize(
    ("snp", "tdx"),
    [
        ("snp", "cpu"),
        ("storage-snp", "storage"),
        ("snp-vms-gpu", "tdx-vms-gpu"),
        ("snp-gcp", "tdx-gcp"),
    ],
)
def test_an_snp_image_writes_the_root_its_tdx_sibling_writes(tmp_path, snp, tdx):
    """The SEV-SNP rewrite is the TDX path's own: the same stock file seals the same bytes."""

    assert _sealed_grub_cfg(tmp_path / snp, snp, "loop3") == _sealed_grub_cfg(
        tmp_path / tdx, tdx, "loop3"
    )


def test_the_rewrite_and_the_refusal_run_on_every_class_after_every_grub_cfg_writer():
    rewrite, refusal = _task(REWRITE_PREFIX), _task(REFUSAL_TASK)
    assert "when" not in rewrite
    assert "when" not in refusal
    for kind in BARE_METAL_SNP:
        variables = _class_variables(kind, Path("/nonexistent"))
        assert variables["dmv_is_snp"] is True and variables["dmv_snp_gcp"] is False
    names = [task.get("name", "") for task in _tasks()]

    def index(prefix: str) -> int:
        (found,) = [
            position for position, name in enumerate(names) if name.startswith(prefix)
        ]
        return found

    # The export reads /boot first; the rewrite and the GCP static file are the only grub.cfg
    # writers after it; the refusal reads the result right before /boot is reconstructed.
    assert (
        index(EXPORT_PREFIX)
        < index(REWRITE_PREFIX)
        < index(GCP_INSTALL_PREFIX)
        < index(REFUSAL_TASK)
    )
    assert index(REFUSAL_TASK) + 1 == index(RECONSTRUCT_PREFIX)
    # After the export, only these tasks touch a grub.cfg at all (the GCP render stages its
    # static file beside the image; the install puts it on /boot).
    touching = [
        name
        for name, task in list(zip(names, _tasks()))[index(EXPORT_PREFIX) + 1 :]
        if re.search(
            r"grub\.cfg|update-grub|grub-mkconfig|grub-install",
            json.dumps({key: value for key, value in task.items() if key != "name"}),
        )
    ]
    assert touching == [
        names[index(REWRITE_PREFIX)],
        names[index(GCP_RENDER_PREFIX)],
        names[index(GCP_INSTALL_PREFIX)],
        REFUSAL_TASK,
    ]
    assert refusal["changed_when"] is False


@pytest.mark.parametrize(
    "grub_cfg",
    [
        # update-grub's output with no rewrite applied.
        _stock_grub_cfg("loop3"),
        # A rewritten file with a loop name outside any linux entry.
        "set default=0\nsearch --no-floppy --fs-uuid --set=root --hint='hostdisk//dev/loop4,gpt13'"
        f" {BOOT_FS_UUID}\nmenuentry 'Ubuntu' {{\n\tlinux\t/vmlinuz-7.0.0-30-generic"
        f" root=/dev/mapper/verity-root verity.roothash={ROOTHASH} fastboot {HARDENING} ro\n}}\n",
        # A comment.
        "# generated on /dev/loop0p13\nset default=0\n",
    ],
    ids=["stock-snp", "search-hint", "comment"],
)
def test_the_seal_refuses_a_loop_device_anywhere_in_the_grub_cfg(tmp_path, grub_cfg):
    boot = _boot(tmp_path, grub_cfg)
    variables = _class_variables("snp", boot)
    result = _run(_task(REFUSAL_TASK), variables, tmp_path)
    assert result.returncode != 0
    assert "names a build-host loop device" in result.stderr
    # The offending lines are named (grep -n) and the file is left as it was.
    assert "/dev/loop" in result.stderr
    assert (boot / "grub/grub.cfg").read_text() == grub_cfg


def test_the_seal_refuses_a_missing_or_unreadable_grub_cfg(tmp_path):
    boot = tmp_path / "boot"
    (boot / "grub").mkdir(parents=True)
    variables = _class_variables("snp", boot)
    result = _run(_task(REFUSAL_TASK), variables, tmp_path)
    assert result.returncode != 0
    assert "has no grub/grub.cfg" in result.stderr
    # A grep that cannot read the file (exit 2) fails closed, never reads as "no match".
    (boot / "grub/grub.cfg").write_text("set default=0\n")
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "grep").write_text(
        '#!/bin/sh\necho "grep: $*: Permission denied" >&2\nexit 2\n'
    )
    (stub / "grep").chmod(0o755)
    result = _run(
        _task(REFUSAL_TASK), variables, tmp_path, path=f"{stub}:/usr/bin:/bin"
    )
    assert result.returncode != 0
    assert "could not read" in result.stderr
