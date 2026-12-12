"""The CPU build-input lock is the lock of ansible/guest/VERSION: vars/cpu-release.yml reads
VERSION instead of repeating it, so a VERSION bump selects cpu-<VERSION>.json."""

import json
from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined

GUEST = Path(__file__).resolve().parents[2] / "ansible/guest"


def _render(expression: str, **variables) -> str:
    def lookup(plugin, path):
        assert plugin == "ansible.builtin.file"
        return (GUEST / "playbooks" / Path(path).relative_to("P")).read_text()

    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = lambda value: str(value).lower() in ("true", "yes", "1")
    environment.globals["lookup"] = lookup
    return environment.from_string(expression).render(**variables)


def test_the_cpu_lock_path_names_the_lock_of_version():
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
    template = release["cpu_build_inputs_lock_path"]
    version = (GUEST / "VERSION").read_text().strip()
    assert version not in template
    path = _render(template, playbook_dir="P", sandbox_node=False, sandbox_release="x")
    assert path == f"P/../../../guest-tools/build-inputs/cpu-{version}.json"
    lock = json.loads((GUEST.parent.parent / f"guest-tools/build-inputs/cpu-{version}.json").read_text())
    assert lock["source_identity"] == version
