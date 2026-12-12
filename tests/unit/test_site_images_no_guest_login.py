"""The vms.chutes.ai site images carry no guest login.

``guest_login`` (``playbooks/group_vars/all.yml``) decides whether an owner-connect image carries
the guest login account (passwordless sudo, the guest's own sshd on :22, written by an idle boot's
``guest_ops`` token). Every site inventory turns it off with ``guest_login_enabled: false``; the
other inventories keep what they had.
"""

from __future__ import annotations

from pathlib import Path

import jinja2
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
GUEST = REPO / "ansible/guest"
SITE_CONTAINER = (
    "cpu-vms",
    "snp-vms",
    "snp-siena-vms",
    "snp-turin-vms",
    "tdx-gcp-vms",
    "snp-gcp-vms",
)
SITE_STORAGE = (
    "storage-vms",
    "storage-snp-vms",
    "storage-snp-siena-vms",
    "storage-snp-turin-vms",
)


def _inventory_vars(name: str) -> dict:
    document = yaml.safe_load((GUEST / f"inventory.{name}.yml").read_text("utf-8"))
    return document["all"]["vars"]


def _site_inventories() -> list[str]:
    """Every site inventory but the sandbox class's (which has no owner access at all)."""
    names = []
    for path in sorted(GUEST.glob("inventory.*-vms.yml")):
        name = path.name[len("inventory.") : -len(".yml")]
        if not _inventory_vars(name).get("sandbox_node"):
            names.append(name)
    return names


def test_the_site_inventories_are_the_container_and_storage_classes():
    assert sorted(_site_inventories()) == sorted(SITE_CONTAINER + SITE_STORAGE)


@pytest.mark.parametrize("name", SITE_CONTAINER + SITE_STORAGE)
def test_every_site_inventory_leaves_out_the_guest_login(name):
    assert _inventory_vars(name)["guest_login_enabled"] is False


def test_no_other_inventory_changes_either_setting():
    site = set(_site_inventories())
    for path in sorted(GUEST.glob("inventory.*.yml")):
        name = path.name[len("inventory.") : -len(".yml")]
        if name in site:
            continue
        values = _inventory_vars(name)
        assert "guest_login_enabled" not in values, name


def _render(expression: str, **variables) -> bool:
    env = jinja2.Environment(undefined=jinja2.StrictUndefined)
    env.filters["bool"] = lambda value: (
        value if isinstance(value, bool) else str(value).strip().lower() in ("true", "1", "yes")
    )
    return env.from_string(expression).render(**variables).strip() == "True"


@pytest.mark.parametrize(
    "variables,expected",
    [
        ({"owner_connect": True}, True),
        ({"owner_connect": True, "guest_login_enabled": False}, False),
        ({"owner_connect": False}, False),
        ({"owner_connect": True, "chutes_provision_workload_only": True}, False),
        ({"owner_connect": "True", "guest_login_enabled": True}, True),
    ],
)
def test_guest_login_follows_owner_connect_workload_only_and_the_inventory(variables, expected):
    expression = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text("utf-8"))[
        "guest_login"
    ]
    assert _render(expression, **variables) is expected


def test_the_cpu_playbook_removes_sshd_unless_the_guest_login_or_byovm_needs_it():
    plays = yaml.safe_load((GUEST / "playbooks/cpu-tee-vm.yml").read_text("utf-8"))
    (task,) = [
        task
        for play in plays
        for task in play.get("tasks", [])
        if task.get("name") == "Remove SSH"
    ]
    assert task["ansible.builtin.include_role"]["name"] == "remove-ssh"
    assert task["when"] == [
        "not (debug_build | default(false) | bool)",
        "not (guest_login | bool)",
        "not (chutes_byovm | default(false) | bool)",
    ]


def _ingress(**variables) -> str:
    role = GUEST / "roles/chutes-ingress-policy"
    defaults = yaml.safe_load((role / "defaults/main.yml").read_text("utf-8"))
    defaults.setdefault("storage_node", False)
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(role / "templates")),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
    )
    return env.get_template("base.nft.j2").render(**{**defaults, **variables})


def test_the_ingress_policy_drops_22_only_without_the_guest_login():
    owner_only = "        elements = { 22, 2202 }\n"
    assert owner_only in _ingress()
    assert owner_only in _ingress(guest_login_enabled=True)
    site = _ingress(guest_login_enabled=False)
    assert owner_only not in site and "        elements = { 2202 }\n" in site
    assert "        elements = { 2202 }\n" in _ingress(chutes_provision_workload_only=True)
    # Nothing else of the ruleset moves.
    assert site == _ingress().replace(owner_only, "        elements = { 2202 }\n")
