"""The guest virtualenv's lock apart from the development lock.

Every image class installs ``/opt/chutes-guest/venv`` from ``src/pyproject.toml`` and
``src/poetry.lock`` (runtime dependencies only). The root ``pyproject.toml`` and ``poetry.lock`` are
the development environment: its main group is the in-guest packages with the dependencies their own
``pyproject.toml`` files declare, its dev group the test and lint tools, and no image copies it.

The two locks pin the same version and files of every package they share, the development lock's
main group is exactly the guest lock, and the guest lock's direct dependencies are exactly the
third-party modules the in-guest packages import.
"""

import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_GUEST_PYPROJECT = _REPO / "src/pyproject.toml"
_GUEST_LOCK = _REPO / "src/poetry.lock"
_DEVELOPMENT_LOCK = _REPO / "poetry.lock"
# Package directories under src/ that no image installs: links into the verifier's and the key
# service's submodules.
_NOT_IN_IMAGES = {"chutes_attest", "chutes_key_vault"}
# Declared dependencies no guest module imports by name, with what needs them.
_USED_INDIRECTLY = {
    "orjson": "fastapi's ORJSONResponse, the default response class of chutes_guest_common.server",
}


def _canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _lock(path):
    return {
        _canonical(package["name"]): package
        for package in tomllib.loads(path.read_text(encoding="utf-8"))["package"]
    }


def _files(package):
    return sorted((entry["file"], entry["hash"]) for entry in package.get("files", []))


def _guest_poetry():
    return tomllib.loads(_GUEST_PYPROJECT.read_text(encoding="utf-8"))["tool"]["poetry"]


def _declared():
    return {_canonical(name) for name in _guest_poetry()["dependencies"] if name != "python"}


def _guest_packages():
    """{import name: directory} of the in-guest Python packages under src/."""
    return {
        path.name: path
        for path in sorted(_REPO.glob("src/*/chutes_*"))
        if path.is_dir() and path.name not in _NOT_IN_IMAGES
    }


def _imported_modules():
    """{top-level module: first importing file} of every third-party import in the in-guest packages
    (function-level and conditional imports included)."""
    packages = _guest_packages()
    found = {}
    for package in packages.values():
        for source in sorted(package.rglob("*.py")):
            tree = ast.parse(source.read_text(encoding="utf-8"), str(source))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                else:
                    continue
                for name in names:
                    top = name.partition(".")[0]
                    if top not in packages and top not in sys.stdlib_module_names:
                        found.setdefault(top, source.relative_to(_REPO).as_posix())
    return found


def _distributions(module, mapping):
    return {_canonical(name) for name in mapping.get(module, [])}


def test_the_locks_pin_the_same_version_and_files_of_every_shared_package():
    guest, development = _lock(_GUEST_LOCK), _lock(_DEVELOPMENT_LOCK)
    shared = sorted(set(guest) & set(development))
    assert shared
    differing = {
        name: (development[name]["version"], guest[name]["version"])
        for name in shared
        if (guest[name]["version"], _files(guest[name]))
        != (development[name]["version"], _files(development[name]))
    }
    assert differing == {}


def test_the_guest_lock_is_the_development_locks_main_group_without_development_tools():
    guest, development = _lock(_GUEST_LOCK), _lock(_DEVELOPMENT_LOCK)
    main = {
        name
        for name, package in development.items()
        if "main" in package["groups"] and package.get("source", {}).get("type") != "directory"
    }
    assert set(guest) == main
    assert {name for name, package in guest.items() if package["groups"] != ["main"]} == set()
    assert {name for name, package in guest.items() if "source" in package} == set()
    poetry = _guest_poetry()
    assert poetry["package-mode"] is False and "group" not in poetry


def test_every_third_party_module_a_guest_package_imports_is_a_declared_dependency():
    """A module that only arrives through another dependency is declared too, so dropping that
    dependency cannot remove it from the guest."""
    declared, mapping = _declared(), packages_distributions()
    undeclared = {
        module: where
        for module, where in _imported_modules().items()
        if not _distributions(module, mapping) & declared
    }
    assert undeclared == {}


def test_every_declared_dependency_is_imported_by_a_guest_package():
    mapping = packages_distributions()
    imported = set().union(
        *(_distributions(module, mapping) for module in _imported_modules())
    )
    assert _declared() - imported == set(_USED_INDIRECTLY)
    server = _REPO / "src/chutes-guest-common/chutes_guest_common/server.py"
    assert "default_response_class=ORJSONResponse" in server.read_text(encoding="utf-8")


def test_no_recipe_file_names_the_development_lock():
    for path in sorted((_REPO / "ansible/guest").rglob("*.yml")):
        text = path.read_text(encoding="utf-8")
        assert "../../../poetry.lock" not in text, path
        assert "../../../pyproject.toml" not in text, path
