from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
GROUP_VARS = ROOT / "ansible/guest/playbooks/group_vars/all.yml"
PLAYBOOK = ROOT / "ansible/guest/playbooks/cpu-tee-vm.yml"
ATTESTATION_TASKS = ROOT / "ansible/guest/roles/attestation-service/tasks/main.yml"
ATTESTATION_USER_FACING = 'attestation_user_facing: "{{ (sandbox_node | default(false) | bool) or owner_connect }}"'


def _ansible_bool(value):
    """Ansible's ``bool`` filter: a bool as is; the strings yes/on/1/true (any case) and the
    integer 1 are true; anything else is false (Ansible is not a test dependency).
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value == 1
    return str(value).strip().lower() in ("yes", "on", "1", "true")


def _environment():
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = _ansible_bool
    return environment


def _owner_connect(**variables):
    expression = yaml.safe_load(GROUP_VARS.read_text(encoding="utf-8"))["owner_connect"]
    return _environment().from_string(expression).render(**variables)


@pytest.mark.parametrize(
    ("cpu_only", "user_instance", "expected"),
    [
        (False, False, False),
        (False, True, True),
        (True, False, True),
        (True, True, True),
    ],
)
def test_owner_connect_authority_covers_every_image_mode(
    cpu_only: bool,
    user_instance: bool,
    expected: bool,
):
    rendered = _owner_connect(cpu_only=cpu_only, user_instance=user_instance)
    assert yaml.safe_load(rendered) is expected


@pytest.mark.parametrize("sandbox_node", [False, "false", "no", 0])
@pytest.mark.parametrize(
    ("cpu_only", "user_instance"),
    [(False, False), (False, True), (True, False), (True, True), ("true", False)],
)
def test_owner_connect_is_cpu_only_or_user_instance_when_the_image_is_not_a_sandbox(
    sandbox_node, cpu_only, user_instance
):
    """With sandbox_node false the value renders byte for byte as ``cpu_only or user_instance``,
    a string ``-e cpu_only=true`` included (the conditional form, not ``and not (...)``).
    """
    expected = (
        _environment()
        .from_string(
            "{{ (cpu_only | default(false)) or (user_instance | default(false)) }}"
        )
        .render(cpu_only=cpu_only, user_instance=user_instance)
    )
    assert (
        _owner_connect(
            cpu_only=cpu_only, user_instance=user_instance, sandbox_node=sandbox_node
        )
        == expected
    )
    assert _owner_connect(cpu_only=cpu_only, user_instance=user_instance) == expected


@pytest.mark.parametrize("sandbox_node", [True, "true", "True", "yes"])
@pytest.mark.parametrize(
    ("cpu_only", "user_instance"), [(True, False), (False, True), ("true", True)]
)
def test_a_sandbox_image_has_no_owner_connect(sandbox_node, cpu_only, user_instance):
    rendered = _owner_connect(
        cpu_only=cpu_only, user_instance=user_instance, sandbox_node=sandbox_node
    )
    assert yaml.safe_load(rendered) is False


@pytest.mark.parametrize(
    ("owner_connect", "sandbox_node", "expected"),
    [
        ("true", None, "true"),
        ("false", None, "false"),
        (True, None, "True"),
        (False, None, "False"),
        ("false", False, "false"),
        ("false", "false", "false"),
        ("false", True, "True"),
        ("false", "true", "True"),
        (False, True, "True"),
    ],
)
def test_attestation_user_facing_follows_owner_connect_unless_sandbox(
    owner_connect, sandbox_node, expected
):
    """``(sandbox_node | default(false) | bool) or owner_connect`` keeps every
    ordinary input's value (a string ``-e owner_connect=false`` included) and is True for the
    sandbox class."""
    expression = ATTESTATION_USER_FACING.split(": ", 1)[1].strip('"')
    variables = {"owner_connect": owner_connect}
    if sandbox_node is not None:
        variables["sandbox_node"] = sandbox_node
    rendered = _environment().from_string(expression).render(**variables)
    assert rendered == expected
    if sandbox_node in (None, False, "false"):
        assert rendered == _environment().from_string("{{ owner_connect }}").render(
            owner_connect=owner_connect
        )


def test_owner_connect_installs_and_the_guest_login_or_byovm_keeps_sshd():
    source = PLAYBOOK.read_text(encoding="utf-8")
    plays = yaml.safe_load(source)

    provision_play = next(
        play
        for play in plays
        if play["name"].startswith("Setup owner-connect provisioning")
    )
    provision = next(
        task
        for task in provision_play["tasks"]
        if task["name"].startswith("Install chutes-provision")
    )
    assert provision["when"] == "owner_connect | bool"

    removal_play = next(play for play in plays if play["name"] == "Remove SSH")
    removal = next(
        task for task in removal_play["tasks"] if task["name"] == "Remove SSH"
    )
    # sshd stays only for the guest login (guest_login: owner_connect, not workload-only and not
    # left out by the inventory) and for a BYOVM image's owner sshd.
    assert removal["when"] == [
        "not (debug_build | default(false) | bool)",
        "not (guest_login | bool)",
        "not (chutes_byovm | default(false) | bool)",
    ]

    # The owner-connect stack's WireGuard install runs in the pinned-runtime play before the
    # checkpoint cut, under the same predicate. That include is the one other use; no other
    # predicate gates the install.
    pinned = next(
        play
        for play in plays
        if play["name"] == "Install the pinned runtime before the checkpoint cut"
    )
    wireguard = next(
        task
        for task in pinned["tasks"]
        if task["name"].startswith("Install WireGuard userspace and tools")
    )
    assert wireguard["when"] == [
        "not (hostvars[groups['host'] | first]['build_checkpoint_hit'] | default(false) | bool)",
        "owner_connect | bool",
    ]
    assert wireguard["ansible.builtin.include_role"] == {
        "name": "chutes-provision",
        "tasks_from": "wireguard.yml",
    }
    assert source.count("owner_connect | bool") == 2
    assert "not (user_instance | default(false))" not in source
    assert (
        "when: (cpu_only | default(false)) or (user_instance | default(false))"
        not in source
    )


def test_standalone_attestation_proxy_is_excluded_from_owner_facing_images():
    """The standalone nginx task (the GPU owner/verifier listener) is for headless standalone guests
    only. cpu-tee-vm.yml sets attestation_user_facing from owner_connect, so every CPU-family image
    (cpu_only: true) keeps its own listener and never installs the proxy, and no task deploys the
    proxy as a k3s DaemonSet."""
    tasks = yaml.safe_load(ATTESTATION_TASKS.read_text(encoding="utf-8"))
    standalone = next(
        task
        for task in tasks
        if task["ansible.builtin.include_tasks"]
        == "deploy-standalone-attestation-proxy.yml"
    )
    assert standalone["when"] == [
        "attestation_standalone | default(false)",
        "not (attestation_user_facing | default(false))",
    ]
    assert not any(
        task.get("ansible.builtin.include_tasks") == "deploy-attestation-proxy.yml"
        for task in tasks
    )

    playbook = PLAYBOOK.read_text(encoding="utf-8")
    assert ATTESTATION_USER_FACING in playbook
    for inventory in sorted((ROOT / "ansible/guest").glob("inventory.*.yml")):
        text = inventory.read_text(encoding="utf-8")
        if inventory.name == "inventory.tdx-vms-gpu.yml":
            assert "cpu_only: false" in text
            continue
        if "cpu_only: true" in text:
            assert "attestation_user_facing" not in text
