"""A GCP image boots one static ``grub.cfg``: the dm-verity role's GCP template and install step,
run through test-local Jinja/shell shims, install byte for byte the GCP predictor's own rendering
(TDX and SEV-SNP, managed and debug); any other kernel, entry or line fails the build.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
DM_VERITY = ROOT / "ansible/guest/roles/dm-verity/tasks/main.yml"
TEMPLATE = ROOT / "ansible/guest/roles/dm-verity/templates/gcp-grub.cfg.j2"
DISABLE_CONSOLE = ROOT / "ansible/guest/roles/disable-console/tasks/main.yml"
SHARED = ROOT / "ansible/guest/playbooks/group_vars/all.yml"
SCRIPTS = ROOT / "guest-tools/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gcp_prediction as model  # noqa: E402

RENDER_TASK = (
    "Render the static GCP grub.cfg (one entry, the class kernel, no environment)"
)
INSTALL_TASK = "Install the static GCP grub.cfg (the class kernel pair, no grubenv)"
REWRITE_PREFIX = "Point every grub linux entry"
EXPORT_PREFIX = "Export direct-boot artifacts"
RECONSTRUCT_PREFIX = "Reconstruct the final boot filesystem"
# The read-only seal step that refuses a build-host loop device in every class's
# grub.cfg sits between the install and the reconstruction.
LOOP_REFUSAL_TASK = (
    "Refuse a build-host loop device in the sealed grub.cfg (every class)"
)
GCP_ONLY = "(provider | default('')) == 'gcp'"
# The rewrite and export tasks, pinned by the sha256 of each task's canonical JSON: the static
# grub path changes neither.
PINNED_TASK_SHA256 = {
    REWRITE_PREFIX: "a2d47d7de350e520f4655b1a90b25509d34c0736ca81e23aacfc03e1e8da168a",
    EXPORT_PREFIX: "807186bf109a75291157f4b254366b69b63ae8762a2f977252edf27859f7b3ed",
}
# The rewrite runs on every class and has no `when`; the test hashes it with this `when`
# added, the form its pin was taken from.
PINNED_FORM_WHEN = {REWRITE_PREFIX: "(not dmv_is_snp) or dmv_snp_gcp"}
ROOTHASH = "405c92d3903bd2f80624877871eea3144b0b7ac67aadbc8c1ae0c6914dc14cba"
RELEASE = yaml.safe_load(SHARED.read_text())["native_kernel_packages"]["release"]
HARDENING_KEYS = (
    "panic=",
    "systemd.import_credentials=",
    "systemd.ssh_auto=",
    "lockdown=",
    "module.sig_enforce=",
)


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


def _environment(**options) -> Environment:
    environment = Environment(undefined=StrictUndefined, **options)
    environment.filters["quote"] = lambda value: shlex.quote(str(value))
    environment.filters["bool"] = lambda value: (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"true", "yes", "1"}
    )
    environment.filters["ternary"] = lambda value, yes, no: yes if value else no
    return environment


def _context(tmp_path: Path, *, tee_type: str, debug: bool, **overrides) -> dict:
    image = tmp_path / "images" / f"1.14.0{'-debug' if debug else ''}.qcow2"
    image.parent.mkdir(parents=True, exist_ok=True)
    return {
        "provider": "gcp",
        "tee_type": tee_type,
        "cpu_only": True,
        "debug_build": "true" if debug else "false",
        "verity_root_hash": ROOTHASH,
        "verity_boot_mount": str(tmp_path / "boot"),
        "final_img_path": str(image),
        "guest_native_kernel_release": RELEASE,
        "dmv_kernel_release": RELEASE,
        **overrides,
    }


def _stock_grub_cfg(roothash: str = ROOTHASH, *, recovery_hash: str = ROOTHASH) -> str:
    """The rewrite task's output over a stock Ubuntu grub.cfg (entries, submenu, recovery)."""
    hardened = (
        f"root=/dev/mapper/verity-root verity.roothash={roothash} fastboot panic=1 "
        "systemd.import_credentials=no systemd.ssh_auto=no lockdown=integrity "
        "module.sig_enforce=1 ro console=tty1 console=ttyS0"
    )
    recovery = hardened.replace(roothash, recovery_hash, 1)
    return (
        'set default=0\nload_env\nif [ "${recordfail}" = 1 ] ; then set timeout=30 ; fi\n'
        "menuentry 'Ubuntu' --class ubuntu $menuentry_id_option 'gnulinux-simple' {\n"
        "\trecordfail\n\tinsmod gzio\n"
        f"\tlinux\t/vmlinuz-{RELEASE} {hardened}\n\tinitrd\t/initrd.img-{RELEASE}\n}}\n"
        "submenu 'Advanced options for Ubuntu' $menuentry_id_option 'gnulinux-advanced' {\n"
        f"\tmenuentry 'Ubuntu, with Linux {RELEASE}' --class ubuntu {{\n"
        f"\t\tlinux\t/vmlinuz-{RELEASE} {hardened}\n\t\tinitrd\t/initrd.img-{RELEASE}\n\t}}\n"
        f"\tmenuentry 'Ubuntu, with Linux {RELEASE} (recovery mode)' --class ubuntu {{\n"
        f"\t\tlinux\t/vmlinuz-{RELEASE} {recovery} recovery nomodeset\n"
        f"\t\tinitrd\t/initrd.img-{RELEASE}\n\t}}\n}}\n"
    )


def _boot(
    tmp_path: Path, *, stock: str | None = None, extra: tuple[str, ...] = ()
) -> Path:
    boot = tmp_path / "boot"
    (boot / "grub").mkdir(parents=True, exist_ok=True)
    (boot / "grub/grub.cfg").write_text(_stock_grub_cfg() if stock is None else stock)
    (boot / "grub/grubenv").write_text("# GRUB Environment Block\nrecordfail=1\n")
    for name in (f"vmlinuz-{RELEASE}", f"initrd.img-{RELEASE}", *extra):
        (boot / name).write_bytes(f"fixture {name}".encode())
    (boot / "vmlinuz").symlink_to(f"vmlinuz-{RELEASE}")
    (boot / "initrd.img").symlink_to(f"initrd.img-{RELEASE}")
    return boot


def _render_static(context: dict, *, extra_token: str = "") -> Path:
    """The template task as Ansible runs it: its ``gcp_kernel_cmdline`` var, then the template
    with the trailing newline kept, written to the task's ``dest``."""
    task = _task(RENDER_TASK)
    environment = _environment()
    cmdline = environment.from_string(task["vars"]["gcp_kernel_cmdline"]).render(
        **context
    )
    template = _environment(keep_trailing_newline=True).from_string(
        TEMPLATE.read_text()
    )
    rendered = template.render(**context, gcp_kernel_cmdline=cmdline + extra_token)
    dest = Path(
        environment.from_string(task["ansible.builtin.template"]["dest"]).render(
            **context
        )
    )
    dest.write_text(rendered)
    return dest


def _install(tmp_path: Path, context: dict) -> subprocess.CompletedProcess:
    script = _environment().from_string(
        _task(INSTALL_TASK)["ansible.builtin.shell"]["cmd"]
    )
    rendered = script.render(**context)
    assert "{{" not in rendered and "{%" not in rendered
    return subprocess.run(
        ["bash", "-c", rendered],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path), "LC_ALL": "C"},
    )


def _linux_tokens(grub_cfg: str) -> list[str]:
    (line,) = [line for line in grub_cfg.splitlines() if line.startswith("\tlinux ")]
    return line.split()[2:]


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
@pytest.mark.parametrize("debug", [False, True], ids=["managed", "debug"])
def test_the_installed_grub_cfg_is_the_predictors_static_rendering(
    tmp_path, tee_type, debug
):
    context = _context(tmp_path, tee_type=tee_type, debug=debug)
    boot = _boot(tmp_path)
    static = _render_static(context)
    result = _install(tmp_path, context)
    assert result.returncode == 0, result.stderr
    installed = (boot / "grub/grub.cfg").read_bytes()
    assert installed == model.render_static_grub_cfg(
        RELEASE, model.gcp_static_cmdline(ROOTHASH, debug_build=debug)
    )
    # The predictor reads back exactly this line from the sealed /boot.
    assert model.static_grub_cmdline(installed, RELEASE) == model.gcp_static_cmdline(
        ROOTHASH, debug_build=debug
    )
    tokens = _linux_tokens(installed.decode())
    consoles = [token for token in tokens if token.startswith("console=")]
    assert consoles == (["console=ttyS0,115200n8"] if debug else [])
    for key in HARDENING_KEYS:
        assert sum(token.startswith(key) for token in tokens) == 1, key
    assert not (boot / "grub/grubenv").exists()
    assert not static.exists()  # the staged rendering is removed
    text = installed.decode()
    for absent in (
        "load_env",
        "save_env",
        "recordfail",
        "insmod",
        "submenu",
        "recovery",
        "search",
    ):
        assert absent not in text, absent


def test_the_masks_are_the_disable_console_roles():
    tasks = yaml.safe_load(DISABLE_CONSOLE.read_text())
    (task,) = [task for task in tasks if "GRUB_CMDLINE_LINUX" in json.dumps(task)]
    role_masks = [
        token.rstrip('"')
        for token in task["ansible.builtin.lineinfile"]["line"].split()
        if "systemd.mask=" in token
    ]
    role_masks = [token[token.index("systemd.mask=") :] for token in role_masks]
    static = _task(RENDER_TASK)["vars"]["gcp_kernel_cmdline"].split()
    assert [
        token for token in static if token.startswith("systemd.mask=")
    ] == role_masks
    assert role_masks == list(model.CONSOLE_MASKS)


def test_the_disable_console_role_says_the_gcp_line_measures_the_masks():
    """The GRUB cmdline comment of the disable-console role says the GCP line measures the masks and
    never calls them inert (removing them would change the GCP prediction, its goldens and the
    captured vTPM logs)."""
    comment = " ".join(
        (ROOT / "ansible/guest/roles/disable-console/tasks/main.yml")
        .read_text()
        .replace("#", " ")
        .split()
    )
    assert "become inert" not in comment
    assert "GRUB measures that line" in comment
    assert "`gcp_prediction.CONSOLE_MASKS`" in comment


def test_a_second_kernel_or_a_missing_initrd_fails_the_build(tmp_path):
    context = _context(tmp_path, tee_type="tdx", debug=False)
    _boot(tmp_path, extra=("vmlinuz-6.8.0-31-generic",))
    _render_static(context)
    result = _install(tmp_path, context)
    assert result.returncode != 0
    assert "must carry exactly the" in result.stderr
    assert "vmlinuz-6.8.0-31-generic" in result.stderr
    second = tmp_path / "second"
    context = _context(second, tee_type="tdx", debug=False)
    boot = _boot(second)
    (boot / f"initrd.img-{RELEASE}").unlink()
    _render_static(context)
    result = _install(second, context)
    assert result.returncode != 0
    assert "must carry exactly the" in result.stderr
    # Never installed on failure: the stock file stays.
    assert (boot / "grub/grub.cfg").read_text() == _stock_grub_cfg()


@pytest.mark.parametrize(
    ("stock", "message"),
    [
        (
            _stock_grub_cfg("cd" * 32),
            "lacks the verity root or hash the static line replaces",
        ),
        (
            _stock_grub_cfg().replace(
                "root=/dev/mapper/verity-root verity.roothash",
                "root=/dev/sda1 verity.roothash",
                1,
            ),
            "lacks the verity root or hash the static line replaces",
        ),
        ("set default=0\n", "has no non-recovery linux entry"),
    ],
    ids=["other-hash", "raw-root", "no-entry"],
)
def test_a_stock_entry_without_the_verity_root_or_hash_fails(tmp_path, stock, message):
    context = _context(tmp_path, tee_type="sev-snp", debug=False)
    boot = _boot(tmp_path, stock=stock)
    _render_static(context)
    result = _install(tmp_path, context)
    assert result.returncode != 0
    assert message in result.stderr
    assert (boot / "grub/grub.cfg").read_text() == stock


def test_a_recovery_entry_is_not_the_static_lines_source(tmp_path):
    """Only non-recovery entries are checked: the static file carries no recovery entry."""
    context = _context(tmp_path, tee_type="tdx", debug=False)
    _boot(tmp_path, stock=_stock_grub_cfg(recovery_hash="ef" * 32))
    _render_static(context)
    result = _install(tmp_path, context)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("extra_token", [" quiet", " console=ttyS0", " panic=0"])
def test_a_rendered_line_outside_the_grammar_fails(tmp_path, extra_token):
    context = _context(tmp_path, tee_type="tdx", debug=False)
    boot = _boot(tmp_path)
    _render_static(context, extra_token=extra_token)
    result = _install(tmp_path, context)
    assert result.returncode != 0
    assert "is not the template over the sidecar grammar" in result.stderr
    assert (boot / "grub/grub.cfg").read_text() == _stock_grub_cfg()


def test_the_class_kernel_release_is_named_exactly(tmp_path):
    context = _context(
        tmp_path, tee_type="tdx", debug=False, dmv_kernel_release="6.8.0-31-generic"
    )
    _boot(tmp_path)
    _render_static(context)
    result = _install(tmp_path, context)
    assert result.returncode != 0
    assert "boots the class's native kernel" in result.stderr
    assert "ls " not in _task(INSTALL_TASK)["ansible.builtin.shell"]["cmd"]
    assert "sort -V" not in _task(INSTALL_TASK)["ansible.builtin.shell"]["cmd"]


@pytest.mark.parametrize(
    "overrides",
    [{"cpu_only": False}, {"chutes_byovm": True}, {"cpu_only": "false"}],
    ids=["not-cpu-only", "owner-build", "cpu-only-string-false"],
)
def test_a_gcp_image_is_a_managed_cpu_image(tmp_path, overrides):
    """The static line always carries the managed pair; the lockdown literal stays the export's
    and the rewrite's alone."""
    context = _context(tmp_path, tee_type="sev-snp", debug=False, **overrides)
    _boot(tmp_path)
    _render_static(context)
    result = _install(tmp_path, context)
    assert result.returncode != 0
    assert "a GCP image is a managed CPU image" in result.stderr


def test_the_template_is_one_entry_without_an_environment():
    assert TEMPLATE.read_text() == (
        "set timeout=0\n"
        "set default=0\n"
        "menuentry 'chutes' {\n"
        "\tlinux /vmlinuz-{{ guest_native_kernel_release }} {{ gcp_kernel_cmdline }}\n"
        "\tinitrd /initrd.img-{{ guest_native_kernel_release }}\n"
        "}\n"
    )


def test_the_gcp_tasks_follow_the_rewrite_and_precede_the_boot_reconstruction():
    names = [task.get("name", "") for task in _tasks()]

    def index(prefix: str) -> int:
        (found,) = [
            position for position, name in enumerate(names) if name.startswith(prefix)
        ]
        return found

    assert (
        index(REWRITE_PREFIX)
        < index(RENDER_TASK)
        < index(INSTALL_TASK)
        < index(RECONSTRUCT_PREFIX)
    )
    assert index(INSTALL_TASK) + 1 == index(LOOP_REFUSAL_TASK)
    assert index(LOOP_REFUSAL_TASK) + 1 == index(RECONSTRUCT_PREFIX)
    for name in (RENDER_TASK, INSTALL_TASK):
        assert _task(name)["when"] == GCP_ONLY
    template = _task(RENDER_TASK)["ansible.builtin.template"]
    assert template["src"] == "gcp-grub.cfg.j2"
    assert template["dest"] == "{{ final_img_path }}.gcp-grub.cfg"


@pytest.mark.parametrize("prefix", sorted(PINNED_TASK_SHA256))
def test_the_rewrite_and_export_tasks_are_pinned(prefix):
    task = dict(_task(prefix))
    if prefix in PINNED_FORM_WHEN:
        assert "when" not in task
        task["when"] = PINNED_FORM_WHEN[prefix]
    digest = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()
    assert digest == PINNED_TASK_SHA256[prefix]
