"""The shared roles stage 0 relies on: vtpm-quoter, never edited by stage 0
(stage 0 builds its own quoter from that source, whose only TPM reset is its lockout-reset mode)
and dm-verity's ``owner_vm_stage0`` GCP branch (the managed static line, admitted for the stage-0
class only)."""

import importlib.util

import yaml

from .conftest import REPO_ROOT

QUOTER_TASKS = REPO_ROOT / "ansible/guest/roles/vtpm-quoter/tasks/main.yml"
QUOTER_DEFAULTS = REPO_ROOT / "ansible/guest/roles/vtpm-quoter/defaults/main.yml"
QUOTER_SOURCE = REPO_ROOT / "ansible/guest/roles/vtpm-quoter/files/vtpm-quote/main.go"
GRUB_TEST = REPO_ROOT / "tests/host/test_gcp_static_grub.py"


def _grub():
    spec = importlib.util.spec_from_file_location("ovm_gcp_static_grub", GRUB_TEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_shared_quoter_is_its_base_source_with_only_the_lockout_reset():
    """Stage 0 never edits the shared vtpm-quoter role: PCR0-9 as a literal, no list parser,
    the plain build command and no role defaults. Stage 0 builds its own quoter from this source
    (roles/owner-vm-stage0/tasks/vtpm-quoter.yml). The source's only TPM reset is its
    --reset-lockout mode."""
    source = QUOTER_SOURCE.read_text()
    assert source.count("DictionaryAttackLockReset(") == 1
    assert 'flag.Bool("reset-lockout", false,' in source
    assert source.count("PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}") == 1
    assert "quotedPCRList" not in source and "strconv" not in source
    tasks = yaml.safe_load(QUOTER_TASKS.read_text())
    (build,) = [
        task for task in tasks if task["name"] == "Build the static vTPM quoter binary"
    ]
    assert build["ansible.builtin.command"]["cmd"] == (
        "/usr/local/go/bin/go build -trimpath -o /usr/local/bin/chutes-vtpm-quote ."
    )
    assert "vtpm_quoter_pcrs" not in QUOTER_TASKS.read_text()
    assert not QUOTER_DEFAULTS.exists()


def test_the_gcp_static_grub_admits_the_stage0_class(tmp_path):
    grub = _grub()
    context = grub._context(
        tmp_path,
        tee_type="sev-snp",
        debug=False,
        chutes_byovm=True,
        owner_vm_stage0=True,
        chutes_owner_kernel_lockdown=True,
    )
    boot = grub._boot(tmp_path)
    grub._render_static(context)
    result = grub._install(tmp_path, context)
    assert result.returncode == 0, result.stderr
    installed = (boot / "grub/grub.cfg").read_bytes()
    # The stage-0 line is the managed GCP static line, byte for byte.
    assert installed == grub.model.render_static_grub_cfg(
        grub.RELEASE, grub.model.gcp_static_cmdline(grub.ROOTHASH, debug_build=False)
    )


def test_the_gcp_static_grub_still_refuses_other_owner_builds(tmp_path):
    grub = _grub()
    for index, overrides in enumerate(
        (
            {"chutes_byovm": True},
            {
                "chutes_byovm": True,
                "owner_vm_stage0": True,
            },  # without the lockdown pair
            {
                "chutes_byovm": True,
                "chutes_owner_kernel_lockdown": True,
            },  # an ordinary owner build
            {
                "cpu_only": False,
                "owner_vm_stage0": True,
                "chutes_owner_kernel_lockdown": True,
            },
        )
    ):
        work = tmp_path / str(index)
        context = grub._context(work, tee_type="sev-snp", debug=False, **overrides)
        grub._boot(work)
        grub._render_static(context)
        result = grub._install(work, context)
        assert result.returncode != 0, overrides
        assert "a GCP image is a managed CPU image" in result.stderr


RESERVE_TASK = (
    "Refuse the owner-VM stage-0 selector (playbooks/owner-vm-stage0.yml only)"
)


def test_every_other_entrypoint_refuses_the_stage0_selector():
    """dm-verity's GCP exception is selected by owner_vm_stage0 with the lockdown pair; only
    owner-vm-stage0.yml may set it, so every other playbook that seals an image refuses it in its first play
    (a playbook importing another inherits that one's first play)."""
    from jinja2 import Environment

    playbooks = REPO_ROOT / "ansible/guest/playbooks"
    checked = []
    for path in sorted(playbooks.glob("*.yml")):
        plays = yaml.safe_load(path.read_text())
        text = path.read_text()
        if path.name == "owner-vm-stage0.yml":
            assert RESERVE_TASK not in text
            continue
        if "import_playbook" in text:
            imported = [
                p["ansible.builtin.import_playbook"]
                for p in plays
                if "ansible.builtin.import_playbook" in p
            ]
            assert imported and all(
                (playbooks / name).exists() for name in imported
            ), path.name
            continue
        if "dm-verity" not in text:
            continue
        (task,) = [t for t in plays[0]["tasks"] if t.get("name") == RESERVE_TASK]
        assert set(task) == {"name", "ansible.builtin.assert"}
        (condition,) = task["ansible.builtin.assert"]["that"]
        environment = Environment()
        environment.filters["bool"] = lambda value: value in (
            True,
            "true",
            "True",
            "yes",
            "1",
            1,
        )
        holds = environment.compile_expression(condition)
        assert (
            holds() and holds(owner_vm_stage0=False) and holds(owner_vm_stage0="false")
        )
        assert not holds(owner_vm_stage0=True) and not holds(owner_vm_stage0="true")
        names = [t["name"] for t in plays[0]["tasks"]]
        effects = [
            i
            for i, t in enumerate(plays[0]["tasks"])
            if set(t)
            & {
                "ansible.builtin.command",
                "ansible.builtin.copy",
                "ansible.builtin.pause",
            }
        ]
        assert names.index(RESERVE_TASK) < min(effects), path.name
        checked.append(path.name)
    assert checked == ["cpu-tee-vm.yml", "gpu-tee-vm.yml"]
