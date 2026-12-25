"""The managed CPU kernel tokens: one contract everywhere.

``MANAGED_KERNEL_TOKENS = (lockdown=integrity, module.sig_enforce=1)``, defined by the boot gate's
bash array, is separate from ``CMDLINE_HARDENING_TOKENS``. One Jinja expression, the lockdown
literal, decides where the pair goes: every managed CPU image; a CPU owner image only with the owner
build switch ``chutes_owner_kernel_lockdown`` (default off); never a GPU image (a GPU owner build
with the switch refuses at ``gpu-tee-vm.yml``'s first play). Checked here: the gate array, the
dm-verity literals and the docs carry the identical pair; the lockdown literal is the same string
in the sidecar and the grub rewrite and evaluates as designed (Ansible's ``bool`` semantics); the GPU
refusal task, its condition and message.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml
from chutes_agent.gpu_boot_gate import CMDLINE_HARDENING_TOKENS
from jinja2 import Environment, StrictUndefined

REPO = Path(__file__).resolve().parents[2]
GATE = REPO / "ansible/guest/roles/security/files/chutes-boot-hardening-gate"
DM_VERITY = REPO / "ansible/guest/roles/dm-verity/tasks/main.yml"
GPU_PLAYBOOK = REPO / "ansible/guest/playbooks/gpu-tee-vm.yml"
README = REPO / "docs/building-images.md"
MEASUREMENTS = REPO / "docs/measurements.md"
CPU_BYOVM_DOC = REPO / "docs/cpu-byovm.md"

MANAGED_KERNEL_TOKENS = ("lockdown=integrity", "module.sig_enforce=1")
PAIR = " ".join(MANAGED_KERNEL_TOKENS)
LOCKDOWN_LITERAL = (
    "((cpu_only | default(false) | bool) and ((not (chutes_byovm | default(false) | bool))"
    " or (chutes_owner_kernel_lockdown | default(false) | bool)))"
)
REFUSAL_TASK = "Refuse the owner kernel lockdown switch on a GPU owner build"
OWNER_COMPOSITION_TASK = "Require the locked nondebug owner GPU composition"


def _environment() -> Environment:
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = lambda value: (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"true", "yes", "1"}
    )
    return environment


def _evaluate(expression: str, **variables) -> bool:
    return bool(_environment().compile_expression(expression)(**variables))


def test_the_gate_array_is_the_source_of_record():
    gate = GATE.read_text()
    rendered = (
        "MANAGED_KERNEL_TOKENS=("
        + " ".join(f'"{token}"' for token in MANAGED_KERNEL_TOKENS)
        + ")"
    )
    assert gate.count("MANAGED_KERNEL_TOKENS=(") == 1
    assert rendered in gate
    assert 'for expected in "${MANAGED_KERNEL_TOKENS[@]}"; do' in gate
    # Separate from the boot-hardening tuple, which has three tokens and never names the pair.
    assert CMDLINE_HARDENING_TOKENS == (
        "panic=1",
        "systemd.import_credentials=no",
        "systemd.ssh_auto=no",
    )
    assert not set(MANAGED_KERNEL_TOKENS) & set(CMDLINE_HARDENING_TOKENS)


def test_the_dm_verity_literals_carry_the_identical_pair_under_one_lockdown_literal():
    text = DM_VERITY.read_text()
    # The CPU sidecar (never a GPU stage 0's), the grub replacement and the grub assertion (regex form).
    sidecar_literal = LOCKDOWN_LITERAL.replace(
        " and (", " and not (owner_vm_stage0_gpu | default(false) | bool) and (", 1
    )
    for literal in (sidecar_literal, LOCKDOWN_LITERAL):
        assert text.count(f"' {PAIR}' if {literal} else ''") == 1
    assert (
        text.count(
            f"' lockdown=integrity module[.]sig_enforce=1' if {LOCKDOWN_LITERAL} else ''"
        )
        == 1
    )
    assert text.count(LOCKDOWN_LITERAL) == 2
    # Of the GPU sidecar lines (management_mode=platform), only an owner VM's stage 0 names the pair itself.
    locked = [
        line.strip()
        for line in text.splitlines()
        if "management_mode=platform" in line and PAIR in line
    ]
    assert len(locked) == 1 and locked[0].startswith('token_suffix="')
    branch = text[: text.index(locked[0])].rstrip().splitlines()[-1]
    assert "owner_vm_stage0_gpu | default(false) | bool" in branch


def test_the_docs_carry_the_pair():
    assert f"`{PAIR}`" in MEASUREMENTS.read_text()
    assert f"` {PAIR}`" in README.read_text()  # the sidecar row
    assert f"`{PAIR}`" in " ".join(CPU_BYOVM_DOC.read_text().split())


@pytest.mark.parametrize(
    "variables,expected",
    [
        ({"cpu_only": True}, True),
        ({"cpu_only": True, "chutes_owner_kernel_lockdown": False}, True),
        ({"cpu_only": True, "chutes_owner_kernel_lockdown": "false"}, True),
        ({"cpu_only": True, "chutes_byovm": True}, False),
        (
            {
                "cpu_only": True,
                "chutes_byovm": True,
                "chutes_owner_kernel_lockdown": False,
            },
            False,
        ),
        (
            {
                "cpu_only": True,
                "chutes_byovm": True,
                "chutes_owner_kernel_lockdown": "false",
            },
            False,
        ),
        (
            {
                "cpu_only": True,
                "chutes_byovm": True,
                "chutes_owner_kernel_lockdown": True,
            },
            True,
        ),
        (
            {
                "cpu_only": True,
                "chutes_byovm": True,
                "chutes_owner_kernel_lockdown": "true",
            },
            True,
        ),
        (
            {
                "cpu_only": "true",
                "chutes_byovm": "true",
                "chutes_owner_kernel_lockdown": "yes",
            },
            True,
        ),
        ({"cpu_only": False, "chutes_owner_kernel_lockdown": True}, False),
        (
            {
                "cpu_only": False,
                "chutes_byovm": True,
                "chutes_owner_kernel_lockdown": True,
            },
            False,
        ),
        ({}, False),
    ],
)
def test_the_lockdown_literal_is_managed_cpu_or_the_opted_in_cpu_owner(
    variables, expected
):
    assert _evaluate(LOCKDOWN_LITERAL, **variables) is expected


def _first_play_tasks():
    plays = yaml.safe_load(GPU_PLAYBOOK.read_text())
    return plays[0]["tasks"]


def test_a_gpu_owner_build_refuses_the_switch_at_its_first_play():
    tasks = _first_play_tasks()
    names = [task["name"] for task in tasks]
    assert names.index(REFUSAL_TASK) == names.index(OWNER_COMPOSITION_TASK) + 1
    assert names[0] == "Require the exact GPU artifact gate"  # the pinned tasks[0]
    task = tasks[names.index(REFUSAL_TASK)]
    assert task["when"] == "chutes_byovm | default(false) | bool"
    assert set(task) == {"name", "ansible.builtin.assert", "when"}
    (that,) = task["ansible.builtin.assert"]["that"]
    assert that == "not (chutes_owner_kernel_lockdown | default(false) | bool)"
    for value in (True, "true", "True", "yes", "1"):
        assert _evaluate(that, chutes_owner_kernel_lockdown=value) is False  # refused
    for value in (False, "false", "no", "0"):
        assert _evaluate(that, chutes_owner_kernel_lockdown=value) is True
    assert _evaluate(that) is True  # absent: passes
    message = " ".join(task["ansible.builtin.assert"]["fail_msg"].split())
    assert "CPU owner images only" in message
    assert "DKMS-built NVIDIA kernel modules" in message
    assert "unsigned" in message
    assert "lockdown=integrity module.sig_enforce=1" in message
    # No overlay path.
    text = yaml.safe_dump(task)
    assert "overlays/" not in text
    # No development validator host (the committed deny list names each one by digest).
    deny = json.loads(
        (REPO / "guest-tools/owner-vm-stage0-anchors/dev-anchors.json").read_text()
    )
    words = set(re.findall(r"[A-Za-z0-9.-]+", text))
    assert not {
        hashlib.sha256(word.lower().encode()).hexdigest() for word in words
    } & set(deny["validator_host_sha256"])
