"""`| bool` hygiene for the guest Ansible tree.

An extra-var is a string, so a bare truthiness test of `debug_build` / `debug_logging` reads
`-e debug_build=false` as true; every Jinja reference to either is piped through `bool`. The renders
use plain jinja2 with test-local shims that follow Ansible's documented string semantics.
"""

import os
import re
from pathlib import Path

import yaml
from jinja2 import ChainableUndefined, Environment, StrictUndefined, nodes
from jinja2.exceptions import TemplateError

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
VARIABLES = frozenset({"debug_build", "debug_logging"})
# Ansible keys whose values are raw Jinja expressions (no {{ }}).
CONDITION_KEYS = frozenset({"when", "that", "failed_when", "changed_when", "until"})
SKIPPED = (GUEST / "roles/luks",)


def _ansible_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"yes", "on", "1", "true"}


def _environment(undefined=StrictUndefined) -> Environment:
    environment = Environment(undefined=undefined)
    environment.filters["bool"] = _ansible_bool
    environment.filters["ternary"] = lambda value, yes, no: yes if value else no
    environment.filters["splitext"] = os.path.splitext
    environment.tests["match"] = (
        lambda value, pattern: re.match(pattern, str(value)) is not None
    )
    return environment


def _sources():
    for path in sorted(GUEST.rglob("*")):
        if not path.is_file() or any(path.is_relative_to(skip) for skip in SKIPPED):
            continue
        if path.suffix in {".yml", ".yaml", ".j2"}:
            yield path


def _strings(value, *, condition=False):
    """Yield (text, is_expression) for every string in a loaded YAML document."""
    if isinstance(value, str):
        yield value, condition and "{{" not in value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item, condition=condition)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, condition=key in CONDITION_KEYS)


def _parse(environment: Environment, text: str, is_expression: bool):
    source = "{{ " + text + " }}" if is_expression else text
    try:
        return [environment.parse(source)]
    except TemplateError:
        # Shell text may contain "{#" (e.g. ${#var}); fall back to the {{ }} bodies alone.
        bodies = re.findall(r"\{\{(.*?)\}\}", text, flags=re.S)
        return [environment.parse("{{ " + body + " }}") for body in bodies]


def _references(node, parents=()):
    if isinstance(node, nodes.Name) and node.name in VARIABLES:
        yield node, parents
    for child in node.iter_child_nodes():
        yield from _references(child, parents + (node,))


def _piped_through_bool(name: nodes.Name, parents: tuple) -> bool:
    current = name
    chain = list(parents)
    while chain:
        parent = chain.pop()
        if isinstance(parent, nodes.Filter) and parent.node is current:
            if parent.name == "bool":
                return True
            if parent.name == "default":
                current = parent
                continue
        return False
    return False


def _bare_sites():
    environment = _environment()
    bare = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".j2":
            candidates = [(text, False)]
        else:
            candidates = [
                item
                for document in yaml.safe_load_all(text)
                if document is not None
                for item in _strings(document)
            ]
        for value, is_expression in candidates:
            if not VARIABLES.intersection(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", value)):
                continue
            for tree in _parse(environment, value, is_expression):
                for name, parents in _references(tree):
                    if not _piped_through_bool(name, parents):
                        bare.append(
                            (str(path.relative_to(ROOT)), " ".join(value.split())[:160])
                        )
    return bare


def test_no_bare_debug_truthiness_in_guest_ansible():
    bare = _bare_sites()
    assert bare == [], "bare debug_build/debug_logging truthiness tests:\n" + "\n".join(
        f"{path}: {value}" for path, value in bare
    )


def test_the_scan_sees_the_piped_references():
    """Not vacuous: the scan parses the piped sites (the CPU playbook, the roles, the filename)."""
    environment = _environment()
    seen = set()
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        candidates = (
            [(text, False)]
            if path.suffix == ".j2"
            else [
                item
                for document in yaml.safe_load_all(text)
                if document
                for item in _strings(document)
            ]
        )
        for value, is_expression in candidates:
            if not VARIABLES.intersection(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", value)):
                continue
            for tree in _parse(environment, value, is_expression):
                if any(True for _ in _references(tree)):
                    seen.add(str(path.relative_to(GUEST)))
    for expected in (
        "playbooks/cpu-tee-vm.yml",
        "playbooks/group_vars/host.yml",
        "roles/cleanup-build-vm/defaults/main.yml",
        "roles/cleanup-build-vm/tasks/cleanup-build.yml",
        "roles/dm-verity/tasks/main.yml",
        "roles/disable-console/tasks/main.yml",
        "roles/chutes-agent/tasks/main.yml",
        "roles/security/tasks/no-egress.yml",
        "roles/chutes-vm-guest/tasks/main.yml",
    ):
        assert expected in seen, expected


def _final_img_path_definitions():
    host = yaml.safe_load(
        (GUEST / "playbooks/group_vars/host.yml").read_text(encoding="utf-8")
    )
    role = yaml.safe_load(
        (GUEST / "roles/cleanup-build-vm/defaults/main.yml").read_text(encoding="utf-8")
    )
    return {
        "group_vars/host.yml": host["final_img_path"],
        "cleanup-build-vm defaults": role["final_img_path"],
    }


def _provenance_debug_arguments():
    """Every `--debug-build` / `--debug-logging` argument value the CPU playbook renders."""
    plays = yaml.safe_load(
        (GUEST / "playbooks/cpu-tee-vm.yml").read_text(encoding="utf-8")
    )
    arguments = []
    for play in plays:
        for task in play.get("tasks", []):
            command = task.get("ansible.builtin.command") or {}
            argv = command.get("argv")
            if isinstance(argv, list):
                for flag, value in zip(argv, argv[1:]):
                    if flag in {"--debug-build", "--debug-logging"} and "{{" in str(
                        value
                    ):
                        arguments.append((task["name"], flag, value))
            elif isinstance(argv, str) and "--debug-build" in argv:
                arguments.append((task["name"], "argv-expression", argv))
    return arguments


def test_string_false_yields_a_non_debug_image_everywhere():
    environment = _environment()
    context = {"img_dir": "/build/images", "build_env": "cpu", "vm_version": "1.14.0"}
    for name, definition in _final_img_path_definitions().items():
        template = environment.from_string(definition)
        for value in ("false", "False", "no", "0", False):
            rendered = template.render(context, debug_build=value)
            assert rendered == "/build/images/cpu/1.14.0.qcow2", (name, value, rendered)
        for value in ("true", "yes", True):
            rendered = template.render(context, debug_build=value)
            assert rendered == "/build/images/cpu/1.14.0-debug.qcow2", (
                name,
                value,
                rendered,
            )

    arguments = _provenance_debug_arguments()
    # The two signed builds (TDX, SNP), the two unsigned debug builds (--debug-logging) and the
    # prepare-only argv expression.
    assert len(arguments) >= 5, arguments
    for task, flag, value in arguments:
        if flag == "argv-expression":
            argv_context = {
                "repo_root": "/repo",
                "final_img_path": "/build/images/cpu/1.14.0.qcow2",
                "vm_version": "1.14.0",
                "reproduction_is_snp": False,
                "reproduction_base": "/build/images/cpu/1.14.0",
                "reproduction_measurement_args": [],
            }
            rendered = environment.from_string(value).render(
                argv_context, debug_build="false", debug_logging="false"
            )
            assert "'--debug-build', 'false'" in rendered, (task, rendered)
            assert "'--debug-logging', 'false'" in rendered, (task, rendered)
            continue
        assert (
            environment.from_string(value).render(
                debug_build="false", debug_logging="false"
            )
            == "false"
        ), (
            task,
            flag,
        )
        assert (
            environment.from_string(value).render(
                debug_build="true", debug_logging="true"
            )
            == "true"
        ), (
            task,
            flag,
        )


def test_every_debug_condition_reads_a_string_like_its_boolean():
    """Each guest condition on the two switches evaluates a string `false`/`true` exactly as the boolean."""
    environment = _environment(undefined=ChainableUndefined)
    checked = 0
    for path in _sources():
        if path.suffix == ".j2":
            continue
        for document in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if document is None:
                continue
            for value, is_expression in _strings(document):
                if not is_expression or not VARIABLES.intersection(
                    re.findall(r"[A-Za-z_][A-Za-z0-9_]*", value)
                ):
                    continue
                expression = environment.compile_expression(value)
                for text, boolean in (("false", False), ("true", True)):
                    try:
                        as_string = expression(debug_build=text, debug_logging=text)
                        as_boolean = expression(
                            debug_build=boolean, debug_logging=boolean
                        )
                    except TemplateError:
                        continue
                    assert bool(as_string) == bool(as_boolean), (
                        str(path.relative_to(ROOT)),
                        value,
                        text,
                    )
                    checked += 1
    assert checked >= 20, checked
