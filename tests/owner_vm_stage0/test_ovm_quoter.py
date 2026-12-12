"""Stage 0's own GCE vTPM quoter: the shared role's unchanged source and steps, with the PCR
selection edited in the build guest's staged copy only (PCR0-9 and the ownership binding PCR15)."""

import importlib.util
import shutil
import subprocess
import sys

import pytest
import yaml

from .conftest import REPO_ROOT

ROLES = REPO_ROOT / "ansible/guest/roles"
TOOL = ROLES / "owner-vm-stage0/files/owner-vm-stage0-quoter-pcrs.py"
STAGE0_TASKS = ROLES / "owner-vm-stage0/tasks/vtpm-quoter.yml"
SHARED_TASKS = ROLES / "vtpm-quoter/tasks/main.yml"
SHARED_SOURCE = ROLES / "vtpm-quoter/files/vtpm-quote/main.go"
PLAYBOOK = REPO_ROOT / "ansible/guest/playbooks/owner-vm-stage0.yml"
STAGE0_LIST = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15]


def _tool():
    spec = importlib.util.spec_from_file_location("owner_vm_stage0_quoter_pcrs", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _tool()


def _flat(tasks):
    for task in tasks:
        if "block" in task:
            yield {key: value for key, value in task.items() if key != "block"}
            yield from _flat(task["block"])
        else:
            yield task


def test_the_stage0_list_is_pcr0_9_and_15():
    defaults = yaml.safe_load((ROLES / "owner-vm-stage0/defaults/main.yml").read_text())
    assert defaults["owner_vm_stage0_quoter_pcrs"] == STAGE0_LIST
    assert tool.parse_pcrs("0,1,2,3,4,5,6,7,8,9,15") == STAGE0_LIST
    assert tool.parse_pcrs("0,4,7,8,9,15") == [0, 4, 7, 8, 9, 15]


@pytest.mark.parametrize(
    "text, reason",
    [
        ("", "empty"),
        ("4,7,8,9,15", "omits PCR0"),
        ("0,1,2,3,4,5,6,7,8,9", "omits PCR15"),
        ("0,1,2,3,5,6,7,8,9,15", "omits PCR4"),
        ("0,4,8,9,15", "omits PCR7"),
        ("0,4,7,9,15", "omits PCR8"),
        ("0,4,7,8,15", "omits PCR9"),
        ("0,4,7,9,8,15", "not ascending and distinct"),
        ("0,4,7,8,9,9,15", "not ascending and distinct"),
        ("0,4,7,8,9,15,24", "out of range"),
        ("0,4,7,8,9,15,-1", "not a PCR index"),
        ("0,4,7,8,9,015", "not a PCR index"),
        ("0, 4,7,8,9,15", "not a PCR index"),
        ("0,4,7,8,9,x", "not a PCR index"),
        ("0,,4,7,8,9,15", "not a PCR index"),
    ],
)
def test_a_list_without_the_required_pcrs_or_out_of_shape_is_refused(text, reason):
    with pytest.raises(tool.SelectionError) as refused:
        tool.parse_pcrs(text)
    assert reason in str(refused.value)


def test_the_tool_edits_exactly_the_one_selection_of_the_shared_source(tmp_path):
    source = SHARED_SOURCE.read_text()
    staged = tmp_path / "main.go"
    staged.write_text(source)
    assert (
        tool.main(["--main-go", str(staged), "--pcrs", "0,1,2,3,4,5,6,7,8,9,15"]) == 0
    )
    edited = staged.read_text()
    assert edited == source.replace(
        "PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}",
        "PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15}",
    )
    assert edited != source
    # The shared source is never touched.
    assert SHARED_SOURCE.read_text() == source


@pytest.mark.parametrize("copies", [0, 2])
def test_a_source_without_exactly_one_selection_is_refused(tmp_path, copies, capsys):
    literal = "PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}"
    text = SHARED_SOURCE.read_text().replace(literal, "PCRs: []int{0}")
    text += ("\n// " + literal) * copies
    staged = tmp_path / "main.go"
    staged.write_text(text)
    assert (
        tool.main(["--main-go", str(staged), "--pcrs", "0,1,2,3,4,5,6,7,8,9,15"]) == 1
    )
    assert f"{copies} times, not exactly once" in capsys.readouterr().err
    assert staged.read_text() == text


def test_a_refused_list_leaves_the_staged_source_unchanged(tmp_path):
    staged = tmp_path / "main.go"
    staged.write_text(SHARED_SOURCE.read_text())
    assert tool.main(["--main-go", str(staged), "--pcrs", "4,7,8,9,15"]) == 1
    assert staged.read_text() == SHARED_SOURCE.read_text()


def test_the_cli_runs_as_the_role_runs_it(tmp_path):
    staged = tmp_path / "main.go"
    staged.write_text(SHARED_SOURCE.read_text())
    result = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--main-go",
            str(staged),
            "--pcrs",
            "0,1,2,3,4,5,6,7,8,9,15",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15}" in staged.read_text()


def test_the_stage0_steps_are_the_shared_roles_over_its_source():
    """Every shared step runs unchanged (the toolchain, telemetry, environment, build command, mode and
    cleanup); stage 0 only adds its list check, the selection tool and its removal, and stages the
    shared role's own files."""
    shared = list(_flat(yaml.safe_load(SHARED_TASKS.read_text())))
    stage0 = list(_flat(yaml.safe_load(STAGE0_TASKS.read_text())))
    by_name = {task["name"]: task for task in stage0}
    stage_source = "Stage the vTPM quoter source"
    cleanup = "Remove the Go toolchain + build caches + source (keep the image minimal)"
    for task in shared:
        if task["name"].endswith("(runtime events)"):
            # The managed classes' own PCR15 selection (chutes_runtime_events); stage 0 selects
            # its PCRs itself and never sets that variable.
            assert task["when"] == "chutes_runtime_events | default(false) | bool"
            continue
        if task["name"] == stage_source:
            (staged,) = [t for t in stage0 if t["name"].startswith(stage_source)]
            assert staged["ansible.builtin.copy"] == {
                **task["ansible.builtin.copy"],
                "src": "../../vtpm-quoter/files/vtpm-quote/",
            }
            assert (
                ROLES / "owner-vm-stage0/files" / staged["ansible.builtin.copy"]["src"]
            ).resolve() == (ROLES / "vtpm-quoter/files/vtpm-quote").resolve()
        elif task["name"] == cleanup:
            ours = by_name[cleanup]
            assert ours["loop"] == task["loop"] + [
                "/usr/local/src/owner-vm-stage0-quoter-pcrs.py"
            ]
            assert {k: v for k, v in ours.items() if k != "loop"} == {
                k: v for k, v in task.items() if k != "loop"
            }
        else:
            assert by_name[task["name"]] == task, task["name"]
    names = [task["name"] for task in stage0]
    select = "Select stage 0's quoted PCRs in the staged copy"
    assert names.index(
        next(n for n in names if n.startswith(stage_source))
    ) < names.index(select)
    assert names.index(select) < names.index("Build the static vTPM quoter binary")
    command = by_name[select]["ansible.builtin.command"]["argv"]
    assert command == [
        "python3",
        "/usr/local/src/owner-vm-stage0-quoter-pcrs.py",
        "--main-go",
        "/usr/local/src/vtpm-quote/main.go",
        "--pcrs",
        "{{ owner_vm_stage0_quoter_pcrs | join(',') }}",
    ]
    check = by_name[names[0]]["ansible.builtin.assert"]["that"]
    assert (
        "[0, 4, 7, 8, 9, 15] | difference(owner_vm_stage0_quoter_pcrs) | length == 0"
        in check
    )


def test_the_playbook_builds_the_stage0_quoter_on_gcp_sev_snp_only_and_never_the_shared_role():
    """GCP SEV-SNP only: a GCP TDX stage 0 has no quoter (RTMR3 is its binding, the AK certificate for
    the token's aud is read from the vTPM's NV index), as the managed GCP TDX image has none.
    """
    plays = yaml.safe_load(PLAYBOOK.read_text())
    (play,) = [
        play
        for play in plays
        if play["name"].startswith("Install stage 0's GCE vTPM quoter")
    ]
    assert play["vars"]["vtpm_go_version"] == "1.24.5"
    assert "vtpm_quoter_pcrs" not in play["vars"]
    (task,) = play["tasks"]
    assert task["ansible.builtin.include_role"] == {
        "name": "owner-vm-stage0",
        "tasks_from": "vtpm-quoter.yml",
    }
    assert task["when"] == [
        "(provider | default('')) == 'gcp'",
        "(tee_type | default('tdx')) == 'sev-snp'",
    ]
    for each in plays:
        for t in each.get("tasks", []):
            assert (
                t.get("ansible.builtin.include_role", {}).get("name") != "vtpm-quoter"
            )


@pytest.mark.skipif(shutil.which("gofmt") is None, reason="gofmt not installed")
def test_the_edited_source_is_gofmt_clean(tmp_path):
    staged = tmp_path / "main.go"
    staged.write_text(tool.select(SHARED_SOURCE.read_text(), STAGE0_LIST))
    result = subprocess.run(
        ["gofmt", "-l", str(staged)], capture_output=True, text=True
    )
    assert result.returncode == 0 and result.stdout == ""
