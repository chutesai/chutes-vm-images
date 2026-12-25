"""One hardening token tuple, encoded identically everywhere.

``chutes_agent.gpu_boot_gate.CMDLINE_HARDENING_TOKENS`` is the producer of record;
the producers that cannot import the agent (``guest-image-provenance.py``, the
dm-verity role's sidecar ``printf``/grub ``sed``, ``vm-artifact-measure.py``, the
boot-hardening gate script, the build and measurement docs) carry byte-identical copies
that this module compares with the tuple.
"""

import hashlib
import importlib.util
import subprocess
from pathlib import Path

import pytest
from chutes_agent.gpu_boot_gate import (
    CMDLINE_HARDENING_TOKENS,
    DEBUG_CONSOLE_TOKEN,
    verity_cmdline_tokens,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "guest-tools/scripts"
README = REPO_ROOT / "docs/building-images.md"
MEASUREMENTS = REPO_ROOT / "docs/measurements.md"
GATE_SCRIPT = (
    REPO_ROOT / "ansible/guest/roles/security/files/chutes-boot-hardening-gate"
)

HARDENING = " ".join(CMDLINE_HARDENING_TOKENS)
# The managed CPU kernel tokens and the one Jinja expression ("the lockdown
# literal") that decides where they go: every managed CPU image, a CPU owner image only with
# chutes_owner_kernel_lockdown, never a GPU image.
MANAGED_PAIR = "lockdown=integrity module.sig_enforce=1"
# What a locked owner image's line carries after the pair.
OWNER_SEAL = "module_blacklist=vfio,uio,nouveau sysctl.kernel.kexec_load_disabled=1"
LOCKDOWN_LITERAL = (
    "((cpu_only | default(false) | bool) and ((not (chutes_byovm | default(false) | bool))"
    " or (chutes_owner_kernel_lockdown | default(false) | bool)))"
)
MANAGED_SUFFIX_LINE = (
    "managed_suffix=\"{{ ' lockdown=integrity module.sig_enforce=1' if "
    # A GPU stage 0 has the locked line of the GPU owner images instead.
    + LOCKDOWN_LITERAL.replace(
        "| bool) and (",
        "| bool) and not (owner_vm_stage0_gpu | default(false) | bool) and (",
        1,
    )
    + " else '' }}\""
)


def _load_script(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_hardening_tuple_is_fixed_and_ordered():
    assert CMDLINE_HARDENING_TOKENS == (
        "panic=1",
        "systemd.import_credentials=no",
        "systemd.ssh_auto=no",
    )
    tokens = verity_cmdline_tokens("f" * 64)
    assert tokens[:3] == [
        "root=/dev/mapper/verity-root",
        f"verity.roothash={'f' * 64}",
        "fastboot",
    ]
    assert tokens[3:6] == list(CMDLINE_HARDENING_TOKENS)
    assert tokens[6:] == ["ro"]
    assert " ".join(tokens) == (
        f"root=/dev/mapper/verity-root verity.roothash={'f' * 64} fastboot {HARDENING} ro"
    )


def test_provenance_script_carries_the_identical_literal():
    provenance = _load_script(
        "guest_image_provenance_hardening", "guest-image-provenance.py"
    )
    assert provenance.CMDLINE_HARDENING_TOKENS == CMDLINE_HARDENING_TOKENS
    assert provenance.DEBUG_CONSOLE_TOKEN == DEBUG_CONSOLE_TOKEN
    source = (SCRIPTS / "guest-image-provenance.py").read_text()
    # The tuple sits between ``fastboot`` and ``ro`` in the schema-3 platform/miner pair
    # validator (``validate_gpu_direct_boot_artifacts``, which builds its own list) and in the
    # canonical platform sidecar (``_canonical_platform_tokens``, shared by the canonical digest,
    # the diagnostics derivation and the schema-4/5 platform sidecar validator, which splices no
    # list of its own).
    assert (
        source.count(
            '"fastboot",\n            *CMDLINE_HARDENING_TOKENS,\n            "ro",'
        )
        == 1
    )
    assert (
        source.count('"fastboot",\n        *CMDLINE_HARDENING_TOKENS,\n        "ro",')
        == 1
    )
    assert "def _canonical_platform_tokens(\n    roothash: str" in source
    assert (
        "expected_tokens = _canonical_platform_tokens(\n"
        '        artifacts["verity_roothash"],' in source
    )


def test_boot_gate_script_carries_the_identical_literal():
    """The measured boot gate cannot import the agent: its bash array is rendered from the
    producer tuple here, so a tuple change fails this test, not only the gate's own literal pin.
    """
    rendered = (
        "EXPECTED_TOKENS=("
        + " ".join(f'"{token}"' for token in CMDLINE_HARDENING_TOKENS)
        + ")"
    )
    source = GATE_SCRIPT.read_text()
    assert source.count("EXPECTED_TOKENS=(") == 1
    assert rendered in source
    assert 'for expected in "${EXPECTED_TOKENS[@]}"; do' in source


def test_the_docs_carry_the_hardened_lines():
    readme = " ".join(README.read_text().split())
    assert (
        "`root=/dev/mapper/verity-root verity.roothash=<hash> fastboot "
        f"{HARDENING} ro`"
    ) in readme
    # The TDX GPU platform sidecar line.
    assert (
        "`root=/dev/mapper/verity-root verity.roothash=<hash> fastboot "
        f"{HARDENING} ro management_mode=platform efi=noruntime`"
    ) in readme
    assert f"`{HARDENING}`" in " ".join(MEASUREMENTS.read_text().split())


# --- dm-verity role: sidecar printf lines, sidecar assertion, grub rewrite ---

DM_VERITY_TASKS = REPO_ROOT / "ansible/guest/roles/dm-verity/tasks/main.yml"


def _flatten(tasks):
    for task in tasks:
        yield task
        for field in ("block", "rescue", "always"):
            yield from _flatten(task.get(field, []))


def _dm_verity_task(prefix: str) -> dict:
    import yaml  # type: ignore[import-untyped]

    role = yaml.safe_load(DM_VERITY_TASKS.read_text())
    return next(task for task in _flatten(role) if task["name"].startswith(prefix))


def test_dm_verity_sidecar_printf_lines_carry_the_tuple_between_fastboot_and_ro():
    export = _dm_verity_task("Export direct-boot artifacts")
    cmd = export["ansible.builtin.shell"]["cmd"]
    printf_lines = [line.strip() for line in cmd.splitlines() if "; printf '" in line]
    # The SEV-SNP GPU platform sidecar (snp-cmdline.platform), the TDX GPU platform
    # sidecar and the CPU/storage/SNP sidecar -- one grammar.
    assert len(printf_lines) == 3
    snp_platform_line, platform_line, generic_line = printf_lines
    snp_platform = snp_platform_line.split("; ", 1)[1]
    platform = platform_line.split("; ", 1)[1]
    generic = generic_line.split("; ", 1)[1]
    # Both GPU sidecars carry efi=noruntime after the mode; the TDX one then an owner's
    # kernel lock, the SEV-SNP one its platform-table token (one printf argument before the
    # console token).
    assert snp_platform_line == platform_line.replace(
        '"${owner_lock_suffix}${console_suffix}" > "${base}.tdx-cmdline.platform"',
        '"${token_suffix}${console_suffix}" > "${base}.snp-cmdline.platform"',
    )
    assert platform.startswith(
        "printf 'root=/dev/mapper/verity-root verity.roothash=%s fastboot "
        f"{HARDENING} ro management_mode=platform efi=noruntime%s\\n'"
    )
    assert platform.endswith(
        '"$roothash" "${owner_lock_suffix}${console_suffix}" > "${base}.tdx-cmdline.platform"'
    )
    assert snp_platform.endswith(
        '"$roothash" "${token_suffix}${console_suffix}" > "${base}.snp-cmdline.platform"'
    )
    assert generic.startswith(
        "printf 'root=/dev/mapper/verity-root verity.roothash=%s fastboot "
        f"{HARDENING} ro%s\\n'"
    )
    # The managed suffix sits after ``ro`` and before the debug console token, as one
    # printf argument, so the ``fastboot <tuple> ro`` substring stays literal; a
    # managed SEV-SNP line's token follows the managed pair.
    assert generic.endswith(
        '"$roothash" "${managed_suffix}${owner_seal_suffix}${token_suffix}${console_suffix}" > '
        '"${base}.${cmdline_suffix}"'
    )
    managed_lines = [
        line.strip()
        for line in cmd.splitlines()
        if line.strip().startswith("managed_suffix=")
    ]
    assert managed_lines == [MANAGED_SUFFIX_LINE]
    # Only the CPU/storage/SNP branch carries it: the two GPU platform branches precede it.
    assert cmd.index(MANAGED_SUFFIX_LINE) > cmd.index('"${base}.tdx-cmdline.platform"')
    # Each hardening key occurs exactly once per printf format string.
    for line in (snp_platform, platform, generic):
        fmt = line.split("'")[1]
        for token in CMDLINE_HARDENING_TOKENS:
            key = token.split("=", 1)[0] + "="
            assert fmt.count(key) == 1, (key, fmt)
    # The debug console conditionals (dev-only, default off) feed both the
    # printf and the sidecar assertion through one variable.
    assert platform_line.startswith(
        "console_suffix=\"{{ ' console=ttyS0,115200n8' if (gpu_debug_console | default(false) | bool) else '' }}\"; "
    )
    assert generic_line.startswith(
        "console_suffix=\"{{ ' console=ttyS0,115200n8' if (debug_build | default(false) | bool) else '' }}\"; "
    )
    # Task conditions: GCP-SNP gets no sidecar.
    assert export["when"] == "(not dmv_is_snp) or (dmv_is_snp and not dmv_snp_gcp)"


def test_dm_verity_export_task_re_reads_and_asserts_the_written_sidecar():
    export = _dm_verity_task("Export direct-boot artifacts")
    cmd = export["ansible.builtin.shell"]["cmd"]
    expected_lines = [
        line.strip()
        for line in cmd.splitlines()
        if line.strip().startswith('expected="')
    ]
    # The SEV-SNP GPU platform sidecar re-reads the same platform grammar.
    assert len(expected_lines) == 3
    snp_platform, platform, generic = expected_lines
    # efi=noruntime on both GPU lines, then an owner's kernel lock on TDX, the SEV-SNP token.
    assert snp_platform == platform.replace("${owner_lock_suffix}", "${token_suffix}")
    assert platform == (
        'expected="root=/dev/mapper/verity-root verity.roothash=${roothash} fastboot '
        f"{HARDENING} ro management_mode=platform efi=noruntime"
        '${owner_lock_suffix}${console_suffix}"'
    )
    assert generic == (
        'expected="root=/dev/mapper/verity-root verity.roothash=${roothash} fastboot '
        f"{HARDENING} ro${{managed_suffix}}"
        '${owner_seal_suffix}${token_suffix}${console_suffix}"'
    )
    assert '[ "$(wc -l < "$sidecar")" -eq 1 ]' in cmd
    assert 'grep -Fxq -- "$expected" "$sidecar" ||' in cmd
    assert (
        "exit 1" in cmd.split('grep -Fxq -- "$expected" "$sidecar"')[1].splitlines()[0]
    )


def test_dm_verity_snp_gpu_sidecar_is_the_platform_grammar_under_its_own_name():
    """An SEV-SNP GPU artifact writes snp-cmdline.platform with the platform grammar,
    selected only for a GPU artifact whose TEE is sev-snp, and removes every TDX/CPU sidecar.
    """
    export = _dm_verity_task("Export direct-boot artifacts")
    cmd = export["ansible.builtin.shell"]["cmd"]
    branch = cmd.split(
        "] && [ \"{{ tee_type | default('tdx') }}\" = sev-snp ]; then", 1
    )[1]
    branch = branch.split("\nelif ", 1)[0]
    assert (
        '"${base}.tdx-cmdline.platform" "${base}.tdx-cmdline.platform.sha256"' in branch
    )
    for stale in ("tdx-cmdline", "tdx-cmdline.miner", "snp-cmdline"):
        assert f'"${{base}}.{stale}" "${{base}}.{stale}.sha256"' in branch, stale
    (printf_line,) = [
        line.strip() for line in branch.splitlines() if "; printf '" in line
    ]
    assert printf_line.endswith('> "${base}.snp-cmdline.platform"')
    fmt = printf_line.split("; printf '", 1)[1].split("'", 1)[0]
    assert fmt == (
        f"root=/dev/mapper/verity-root verity.roothash=%s fastboot {HARDENING} "
        "ro management_mode=platform efi=noruntime%s\\n"
    )
    assert 'sidecar="${base}.snp-cmdline.platform"' in branch
    assert 'echo "platform_cmdline=$(cat "$sidecar")"' in cmd


def test_dm_verity_grub_rewrite_pins_the_tuple_and_counts_every_root_line():
    grub = _dm_verity_task("Point every grub linux entry")
    # Every class, the bare-metal SEV-SNP images too (no build-host loop device
    # may stay in their grub.cfg; tests/host/test_sealed_grub_root.py runs it per class).
    assert "when" not in grub
    shell = grub["ansible.builtin.shell"]
    replacement = (
        "\\1 root=/dev/mapper/verity-root verity.roothash={{ verity_root_hash }} fastboot "
        f"{HARDENING}{{{{ ' {MANAGED_PAIR}' if {LOCKDOWN_LITERAL} else '' }}}}#'"
    )
    assert shell.count(replacement) == 1
    # Stale tokens are stripped before the rewrite (idempotent, never duplicated).
    for pattern in (
        "-e 's#[[:space:]]+verity\\.roothash=[^[:space:]]+##g'",
        "-e 's#[[:space:]]+fastboot([[:space:]]|$)#\\1#g'",
        "-e '/^[[:space:]]*linux[[:space:]]/ s#[[:space:]]+panic=[^[:space:]]*##g'",
        "-e '/^[[:space:]]*linux[[:space:]]/ s#[[:space:]]+systemd\\.import_credentials=[^[:space:]]*##g'",
        "-e '/^[[:space:]]*linux[[:space:]]/ s#[[:space:]]+systemd\\.ssh_auto=[^[:space:]]*##g'",
        "-e '/^[[:space:]]*linux[[:space:]]/ s#[[:space:]]+lockdown=[^[:space:]]*##g'",
        "-e '/^[[:space:]]*linux[[:space:]]/ s#[[:space:]]+module\\.sig_enforce=[^[:space:]]*##g'",
    ):
        assert shell.count(pattern) == 1, pattern
    # The grep assertion: hardened-line count equals the count of linux lines
    # carrying root=, n >= 1, the raw-device guard, no repeated hardening key.
    assert (
        "hardened='root=/dev/mapper/verity-root verity\\.roothash={{ verity_root_hash }} fastboot "
        "panic=1 systemd\\.import_credentials=no systemd\\.ssh_auto=no"
        "{{ ' lockdown=integrity module[.]sig_enforce=1' if "
        + LOCKDOWN_LITERAL
        + " else '' }}'"
    ) in shell
    assert (
        'n=$(grep -cE "^[[:space:]]*linux[[:space:]].*[[:space:]]${hardened}([[:space:]]|$)" "$cfg" || true)'
        in shell
    )
    assert (
        "r=$(grep -cE '^[[:space:]]*linux[[:space:]].*[[:space:]]root=' \"$cfg\" || true)"
        in shell
    )
    assert '[ "$n" -ge 1 ] ||' in shell
    assert '[ "$n" -eq "$r" ] ||' in shell
    assert "root=/dev/(loop|sd|vd|nbd)" in shell
    assert (
        "for key in 'panic=' 'systemd\\.import_credentials=' 'systemd\\.ssh_auto=' 'lockdown=' "
        "'module\\.sig_enforce='; do" in shell
    )
    assert 'grep -qE "[[:space:]]${key}[^[:space:]]*.*[[:space:]]${key}"' in shell


# A TDX GPU image (no cpu_only): the variable set of the grub tests below.
GPU_RENDER = {"cpu_only": False, "gpu_artifact": True, "tee_type": "tdx"}


def _ansible_environment():
    from jinja2 import Environment, StrictUndefined

    environment = Environment(undefined=StrictUndefined)
    # Ansible's bool filter: the strings true/yes/1 (any case) are true -- never Python's bool,
    # which reads the extra-var string 'false' as true.
    environment.filters["bool"] = lambda value: (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"true", "yes", "1"}
    )
    environment.filters["ternary"] = lambda value, yes, no: yes if value else no
    environment.filters["splitext"] = lambda value: __import__("os").path.splitext(
        value
    )
    return environment


def _rendered_grub_rewrite(tmp_path: Path, roothash: str, **variables) -> Path:
    """The grub rewrite task rendered through jinja2 with an explicit variable set (the
    managed kernel tokens depend on cpu_only / chutes_byovm / chutes_owner_kernel_lockdown).
    """
    grub = _dm_verity_task("Point every grub linux entry")
    context = {
        "verity_boot_mount": str(tmp_path),
        "verity_root_hash": roothash,
        **(variables or GPU_RENDER),
    }
    shell = (
        _ansible_environment()
        .from_string(grub["ansible.builtin.shell"])
        .render(**context)
    )
    assert "{{" not in shell
    script = tmp_path / "grub-rewrite.sh"
    script.write_text(shell)
    return script


def test_dm_verity_grub_rewrite_executes_idempotently_and_fails_on_an_unrewritten_root_line(
    tmp_path,
):
    import subprocess

    roothash = "a" * 64
    cfg_dir = tmp_path / "grub"
    cfg_dir.mkdir()
    cfg = cfg_dir / "grub.cfg"
    cfg.write_text(
        "set default=0\n"
        "menuentry 'Ubuntu' {\n"
        "\tlinux\t/vmlinuz-7.0.0-30-generic root=UUID=1234 ro console=ttyS0,115200n8"
        " systemd.mask=getty@tty1.service ro panic=0 systemd.ssh_auto=yes\n"
        "\tinitrd\t/initrd.img-7.0.0-30-generic\n"
        "}\n"
        "menuentry 'Ubuntu recovery' {\n"
        "\tlinux\t/vmlinuz-7.0.0-30-generic root=UUID=1234 ro single fastboot"
        " verity.roothash=deadbeef\n"
        "\tinitrd\t/initrd.img-7.0.0-30-generic\n"
        "}\n"
    )
    script = _rendered_grub_rewrite(tmp_path, roothash)
    first = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert "rewrote 2 grub linux entries" in first.stdout
    rewritten = cfg.read_text()
    linux_lines = [
        line for line in rewritten.splitlines() if line.lstrip().startswith("linux")
    ]
    assert len(linux_lines) == 2
    for line in linux_lines:
        tokens = line.split()
        assert tokens[2:9] == verity_cmdline_tokens(roothash)
        for token in CMDLINE_HARDENING_TOKENS:
            key = token.split("=", 1)[0] + "="
            assert sum(1 for t in tokens if t.startswith(key)) == 1, line
    # A stale ``panic=0``/``systemd.ssh_auto=yes`` behind ``ro`` was stripped.
    assert "panic=0" not in rewritten and "systemd.ssh_auto=yes" not in rewritten
    # Idempotent: a second run leaves the same bytes.
    second = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert second.returncode == 0, second.stderr
    assert cfg.read_text() == rewritten
    # A linux line without root= (recovery stanza) is neither rewritten nor counted.
    with cfg.open("a") as handle:
        handle.write("\tlinux /vmlinuz-x quiet\n")
    third = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert third.returncode == 0 and "rewrote 2 grub linux entries" in third.stdout
    # A linux line whose root= the sed does not rewrite is counted and fails the build.
    with cfg.open("a") as handle:
        handle.write("\tlinux /vmlinuz-x quiet root=/dev/mapper/other\n")
    fourth = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert fourth.returncode != 0
    assert "3 grub linux lines carry root= but only 2" in fourth.stderr


def test_dm_verity_grub_rewrite_fails_when_a_line_repeats_a_hardening_key(tmp_path):
    import subprocess

    roothash = "a" * 64
    cfg_dir = tmp_path / "grub"
    cfg_dir.mkdir()
    cfg = cfg_dir / "grub.cfg"
    cfg.write_text(
        "menuentry 'Ubuntu' {\n"
        "\tlinux\t/vmlinuz-7.0.0-30-generic root=UUID=1234 ro\n"
        "}\n"
    )
    script = _rendered_grub_rewrite(tmp_path, roothash)
    assert (
        subprocess.run(["bash", str(script)], capture_output=True, text=True).returncode
        == 0
    )
    # Simulate a later authoring site appending a second key after the rewrite:
    # the assertion alone (without the strip) must reject it.
    shell = script.read_text()
    marker = "if grep -qE '^[[:space:]]*linux[[:space:]].*root=/dev/(loop|sd|vd|nbd)'"
    assertion_only = "set -e\ncfg=" + str(cfg) + "\n" + shell[shell.index(marker) :]
    check = tmp_path / "grub-assert.sh"
    check.write_text(assertion_only)
    assert (
        subprocess.run(["bash", str(check)], capture_output=True, text=True).returncode
        == 0
    )
    cfg.write_text(cfg.read_text().replace(" ro\n", " ro panic=0\n"))
    result = subprocess.run(["bash", str(check)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "hardening key panic= more than once" in result.stderr


def test_vm_artifact_measure_carries_the_identical_literal():
    measure = _load_script("vm_artifact_measure_hardening", "vm-artifact-measure.py")
    assert measure.CMDLINE_HARDENING_TOKENS == CMDLINE_HARDENING_TOKENS
    source = (SCRIPTS / "vm-artifact-measure.py").read_text()
    assert '"break=",' in source  # break= is on the BYOVM denylist
    # ... and the bare token (initramfs-tools' break=premount).
    assert 'w == "break"' in source
    assert "for token in CMDLINE_HARDENING_TOKENS:" in source


# --- The managed CPU kernel tokens -------------------------------------

LOCKDOWN_RENDERS = {
    # name: (variables, pair expected)
    "managed-cpu": ({"cpu_only": True}, True),
    "managed-cpu-switch-false": (
        {"cpu_only": True, "chutes_owner_kernel_lockdown": False},
        True,
    ),
    "cpu-owner-switch-absent": ({"cpu_only": True, "chutes_byovm": True}, False),
    "cpu-owner-switch-false": (
        {"cpu_only": True, "chutes_byovm": True, "chutes_owner_kernel_lockdown": False},
        False,
    ),
    "cpu-owner-switch-string-false": (
        {
            "cpu_only": True,
            "chutes_byovm": True,
            "chutes_owner_kernel_lockdown": "false",
        },
        False,
    ),
    "cpu-owner-switch-true": (
        {"cpu_only": True, "chutes_byovm": True, "chutes_owner_kernel_lockdown": True},
        True,
    ),
    "cpu-owner-switch-string-true": (
        {
            "cpu_only": True,
            "chutes_byovm": True,
            "chutes_owner_kernel_lockdown": "true",
        },
        True,
    ),
    "tdx-gpu-switch-true": (
        {
            "cpu_only": False,
            "gpu_artifact": True,
            "tee_type": "tdx",
            "chutes_owner_kernel_lockdown": True,
        },
        False,
    ),
}


def _grub_fixture(tmp_path: Path) -> Path:
    cfg_dir = tmp_path / "grub"
    cfg_dir.mkdir()
    cfg = cfg_dir / "grub.cfg"
    cfg.write_text(
        "menuentry 'Ubuntu' {\n"
        "\tlinux\t/vmlinuz-7.0.0-30-generic root=UUID=1234 ro lockdown=none"
        " module.sig_enforce=0 quiet\n"
        "}\n"
        "menuentry 'Ubuntu recovery' {\n"
        "\tlinux\t/vmlinuz-7.0.0-30-generic root=UUID=1234 ro single\n"
        "}\n"
    )
    return cfg


@pytest.mark.parametrize("render", sorted(LOCKDOWN_RENDERS))
def test_grub_rewrite_adds_the_managed_pair_exactly_when_the_lockdown_literal_holds(
    tmp_path, render
):
    variables, expected = LOCKDOWN_RENDERS[render]
    roothash = "c" * 64
    cfg = _grub_fixture(tmp_path)
    script = _rendered_grub_rewrite(tmp_path, roothash, **variables)
    first = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    rewritten = cfg.read_text()
    linux_lines = [
        line for line in rewritten.splitlines() if line.lstrip().startswith("linux")
    ]
    assert len(linux_lines) == 2
    for line in linux_lines:
        tokens = line.split()
        # The hardening tuple stays literal between fastboot and the managed pair (or ro).
        assert tokens[2:8] == verity_cmdline_tokens(roothash)[:6]
        if expected:
            assert tokens[8:10] == MANAGED_PAIR.split()
        for key in ("lockdown=", "module.sig_enforce="):
            assert sum(token.startswith(key) for token in tokens) == (
                1 if expected else 0
            )
    # The stale host-authorable values are gone in every render.
    assert "lockdown=none" not in rewritten and "module.sig_enforce=0" not in rewritten
    second = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert second.returncode == 0 and cfg.read_text() == rewritten


def test_grub_rewrite_refuses_a_repeated_managed_key(tmp_path):
    roothash = "c" * 64
    cfg = _grub_fixture(tmp_path)
    script = _rendered_grub_rewrite(tmp_path, roothash, cpu_only=True)
    assert subprocess.run(["bash", str(script)], capture_output=True).returncode == 0
    shell = script.read_text()
    marker = "if grep -qE '^[[:space:]]*linux[[:space:]].*root=/dev/(loop|sd|vd|nbd)'"
    check = tmp_path / "grub-assert.sh"
    check.write_text("set -e\ncfg=" + str(cfg) + "\n" + shell[shell.index(marker) :])
    assert subprocess.run(["bash", str(check)], capture_output=True).returncode == 0
    rewritten = cfg.read_text()
    for appended in (" lockdown=none", " module.sig_enforce=0"):
        cfg.write_text(rewritten.replace(" quiet\n", appended + " quiet\n"))
        result = subprocess.run(["bash", str(check)], capture_output=True, text=True)
        assert result.returncode != 0
        assert "more than once" in result.stderr
    cfg.write_text(rewritten)
    # A managed image whose rewritten line lacks the pair is not counted as hardened.
    cfg.write_text(cfg.read_text().replace(" " + MANAGED_PAIR, "", 1))
    result = subprocess.run(["bash", str(check)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "carry root= but only" in result.stderr


def _truthy(value) -> bool:
    """Ansible's bool filter (see ``_ansible_environment``)."""

    return (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"true", "yes", "1"}
    )


def _export_sidecar(tmp_path: Path, **variables) -> subprocess.CompletedProcess:
    """The export rendered for one variable set: the role's facts --
    the exact kernel release and the managed-bare-metal flag -- as the role computes them, a
    declared kernel lock over the synthetic kernel for a managed build, and a fake declared
    platform-table document whose role token a managed SEV-SNP render carries."""

    export = _dm_verity_task("Export direct-boot artifacts")
    boot = tmp_path / "boot"
    boot.mkdir(parents=True)
    (boot / "vmlinuz-7.0.0-28-generic").write_bytes(b"kernel")
    (boot / "initrd.img-7.0.0-28-generic").write_bytes(b"initrd")
    out = tmp_path / "out"
    out.mkdir()
    lock = tmp_path / "kernel-lock.json"
    lock.write_text(
        '{"status": "declared", "expected_sha256": "'
        + hashlib.sha256(b"kernel").hexdigest()
        + '"}'
    )
    managed = variables.get("provider") != "gcp" and not _truthy(
        variables.get("chutes_byovm", False)
    )
    context = {
        "verity_boot_mount": str(boot),
        "final_img_path": str(out / "1.14.0.qcow2"),
        "verity_root_hash": "ab" * 32,
        "gpu_debug_console": False,
        "debug_build": False,
        "dmv_is_snp": False,
        "dmv_kernel_release": "7.0.0-28-generic",
        "dmv_managed_bare_metal": managed,
        "dmv_snp_token_role": "chute",
        "guest_kernel_lock_path": str(lock),
        **variables,
    }
    if context["dmv_is_snp"] and managed and "repo_root" not in variables:
        from tests.unit.test_snp_sidecar_token import _declared_platform_tables, _tree, _write

        root = _tree(tmp_path / "platform-tables")
        document = _declared_platform_tables(root)
        context["repo_root"] = str(root)
        context["snp_platform_tables_path"] = str(
            _write(tmp_path / "platform-tables.json", document)
        )
        context.setdefault("_token", document["roles"]["chute"]["token"])
    script = (
        _ansible_environment()
        .from_string(export["ansible.builtin.shell"]["cmd"])
        .render(**context)
    )
    result = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True)
    result.token = context.get("_token")
    return result


# GPU builds take the platform-sidecar branches (asserted above), never the CPU sidecar.
CPU_SIDECAR_RENDERS = sorted(
    name
    for name, (variables, _) in LOCKDOWN_RENDERS.items()
    if not variables.get("gpu_artifact")
)


@pytest.mark.parametrize("render", CPU_SIDECAR_RENDERS)
@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_cpu_sidecar_export_carries_the_pair_exactly_when_the_lockdown_literal_holds(
    tmp_path, render, tee
):
    variables, expected = LOCKDOWN_RENDERS[render]
    snp = tee == "sev-snp"
    result = _export_sidecar(
        tmp_path, dmv_is_snp=snp, tee_type=tee, gpu_artifact=False, **variables
    )
    assert result.returncode == 0, result.stderr
    sidecar = tmp_path / "out" / ("1.14.0.snp-cmdline" if snp else "1.14.0.tdx-cmdline")
    base = f"root=/dev/mapper/verity-root verity.roothash={'ab' * 32} fastboot {HARDENING} ro"
    # A managed SEV-SNP line carries its role's token after
    # the managed pair (the fake declared platform-table document); an owner line and every TDX
    # line none.
    owner = _truthy(variables.get("chutes_byovm", False))
    token = result.token if snp and not owner else None
    assert (token is not None) == (snp and not owner)
    assert sidecar.read_text() == (
        base
        + (" " + MANAGED_PAIR if expected else "")
        + (" " + OWNER_SEAL if expected and owner else "")
        + (" " + token if token else "")
        + "\n"
    )


def test_the_owner_vm_stage0_line_keeps_the_pair_alone(tmp_path):
    result = _export_sidecar(
        tmp_path,
        gpu_artifact=False,
        cpu_only=True,
        chutes_byovm=True,
        chutes_owner_kernel_lockdown=True,
        owner_vm_stage0=True,
    )
    assert result.returncode == 0, result.stderr
    line = (tmp_path / "out/1.14.0.tdx-cmdline").read_text()
    assert line.endswith(f" ro {MANAGED_PAIR}\n")


def test_cpu_sidecar_export_keeps_the_console_token_after_the_managed_pair(tmp_path):
    result = _export_sidecar(
        tmp_path, cpu_only=True, debug_build=True, gpu_artifact=False
    )
    assert result.returncode == 0, result.stderr
    assert (
        (tmp_path / "out/1.14.0.tdx-cmdline")
        .read_text()
        .endswith(f" ro {MANAGED_PAIR} console=ttyS0,115200n8\n")
    )


def test_a_gpu_stage0_boots_the_locked_line_of_the_gpu_owner_images(tmp_path):
    result = _export_sidecar(
        tmp_path,
        cpu_only=True,
        chutes_byovm=True,
        chutes_owner_kernel_lockdown=True,
        owner_vm_stage0=True,
        owner_vm_stage0_gpu=True,
        gpu_artifact=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out/1.14.0.tdx-cmdline").read_text().endswith(
        f" {HARDENING} ro management_mode=platform efi=noruntime {MANAGED_PAIR} {OWNER_SEAL}\n"
    )


# --- the platform-table key literal and the TDX/SEV-SNP platform line grammar ----------------

PLATFORM_TABLES_KEY_LITERAL = "chutes.platform_tables="
FIRMWARE_ROOT = REPO_ROOT / "firmware"


def test_the_platform_table_key_is_identical_in_every_copy():
    from chutes_agent import gpu_boot_gate

    provenance = _load_script(
        "guest_image_provenance_platform_key", "guest-image-provenance.py"
    )
    driver = _load_script("snp_platform_tables_platform_key", "snp-platform-tables.py")
    spec = importlib.util.spec_from_file_location(
        "platform_guard_vectors_platform_key", FIRMWARE_ROOT / "platform_guard_vectors.py"
    )
    vectors = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(vectors)
    # The producer of record (the gate) and every copy that cannot import it.
    assert gpu_boot_gate.PLATFORM_TABLES_KEY == PLATFORM_TABLES_KEY_LITERAL
    assert provenance.PLATFORM_TABLES_KEY == PLATFORM_TABLES_KEY_LITERAL
    assert driver.TOKEN_KEY == PLATFORM_TABLES_KEY_LITERAL
    assert vectors.TOKEN_KEY == PLATFORM_TABLES_KEY_LITERAL
    patch = (
        FIRMWARE_ROOT / "patches/amd-sev-checked/0004-snp-acpi-transcript-check.patch"
    ).read_text()
    assert f'#define CHUTES_PTG_TOKEN_KEY    "{PLATFORM_TABLES_KEY_LITERAL}"' in patch
    # The member bound and the line budget are the same numbers.
    assert (
        gpu_boot_gate.PLATFORM_TABLES_MAX_MEMBERS
        == provenance.PLATFORM_TABLES_MAX_MEMBERS
        == driver.MAX_MEMBERS
        == 16
    )
    assert "#define CHUTES_PTG_MAX_MEMBERS  16" in patch
    assert provenance.PLATFORM_TABLES_LINE_BUDGET == driver.LINE_BUDGET == 2033
    # efi=noruntime is one literal too.
    assert gpu_boot_gate.EFI_NORUNTIME_TOKEN == provenance.EFI_NORUNTIME_TOKEN
    assert gpu_boot_gate.EFI_NORUNTIME_TOKEN == "efi=noruntime"
    # An owner VM's GPU stage 0 boots, and its gate requires, the locked line of the GPU owner images.
    lock = " ".join(gpu_boot_gate.KERNEL_LOCK_TOKENS)
    assert lock == f"{MANAGED_PAIR} {OWNER_SEAL}"
    role = (REPO_ROOT / "ansible/guest/roles/dm-verity/tasks/main.yml").read_text()
    assert f'token_suffix=" management_mode=platform efi=noruntime {lock}"' in role
    # The dm-verity export never spells the key: it takes the token from the driver alone.
    tasks = DM_VERITY_TASKS.read_text()
    assert "chutes.platform_tables" not in tasks
    assert tasks.count('snp-platform-tables.py" --mode token --role "$token_role"') == 1


def test_the_hardening_tuple_carries_no_efi_or_platform_table_token():
    # The tuple stays the three tokens between fastboot and ro; efi=noruntime and the
    # platform-table token follow the mode instead (a fourth token in the tuple fails here).
    assert CMDLINE_HARDENING_TOKENS == (
        "panic=1",
        "systemd.import_credentials=no",
        "systemd.ssh_auto=no",
    )
    assert len(CMDLINE_HARDENING_TOKENS) == 3
    assert not any(
        token.startswith(("efi=", PLATFORM_TABLES_KEY_LITERAL))
        for token in CMDLINE_HARDENING_TOKENS
    )
    assert verity_cmdline_tokens("a" * 64)[-1] == "ro"


@pytest.mark.parametrize(
    ("tee_type", "token", "console"),
    [
        ("tdx", None, False),
        ("tdx", None, True),
        ("sev-snp", "snp", False),
        ("sev-snp", "snp", True),
    ],
    ids=["tdx", "tdx-console", "sev-snp", "sev-snp-console"],
)
def test_the_twins_render_and_parse_one_grammar(tee_type, token, console):
    """The TDX and SEV-SNP GPU platform lines (the twins) share one grammar; the SEV-SNP line adds
    its platform-table token. The provenance tool renders it and the boot gate parses it."""
    from chutes_agent.gpu_boot_gate import (
        EFI_NORUNTIME_TOKEN,
        GpuBootGateError,
        parse_kernel_mode,
    )

    provenance = _load_script(
        "guest_image_provenance_platform_lines", "guest-image-provenance.py"
    )
    members = sorted(
        hashlib.sha384(f"synthetic twin member {index}".encode()).hexdigest()
        for index in range(3)
    )
    platform_token = PLATFORM_TABLES_KEY_LITERAL + ",".join(members) if token else None
    roothash = "c" * 64
    tokens = provenance._canonical_platform_tokens(
        roothash, debug_console=console, platform_tables_token=platform_token
    )
    line = " ".join(tokens)
    # The rendered line is the grammar's: the mode, efi=noruntime, the token, the console.
    tail = ["management_mode=platform", EFI_NORUNTIME_TOKEN]
    tail += [platform_token] if platform_token else []
    tail += [DEBUG_CONSOLE_TOKEN] if console else []
    assert tokens == [*verity_cmdline_tokens(roothash), *tail]
    # The producer of record parses exactly it (behind the firmware's load option) ...
    assert parse_kernel_mode(
        f"initrd=initrd {line}", tee_type=tee_type, debug_console=console
    ) == ("platform", roothash)
    # ... and the canonical digest is the sidecar's (with its newline).
    assert (
        provenance.canonical_platform_cmdline_sha256(
            roothash, debug_console=console, platform_tables_token=platform_token
        )
        == hashlib.sha256((line + "\n").encode("ascii")).hexdigest()
    )
    # The other TEE's line is not this TEE's grammar.
    other = "sev-snp" if tee_type == "tdx" else "tdx"
    with pytest.raises(GpuBootGateError):
        parse_kernel_mode(
            f"initrd=initrd {line}", tee_type=other, debug_console=console
        )
