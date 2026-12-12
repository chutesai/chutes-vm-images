"""The GPU role's NVIDIA downloads name their repository root through one variable whose committed
default is NVIDIA's URL; a mirror cannot change the locked checksums.
"""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
UNIT_DIR = ROOT / "tests/unit"
if str(UNIT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIT_DIR))
import build_gate_testkit as gate  # noqa: E402
from tree_files import rglob_following_links  # noqa: E402

GUEST = ROOT / "ansible/guest"
DEVICE_SETUP = GUEST / "roles/gpu/tasks/device-setup.yml"
GPU_DEFAULTS = GUEST / "roles/gpu/defaults/main.yml"
GPU_LOCKS = (
    ROOT / "guest-tools/build-inputs/gpu-1.14.0.json",
    ROOT / "guest-tools/build-inputs/gpu-snp-1.14.0.json",
)
NVIDIA_ROOT = "https://developer.download.nvidia.com/compute/cuda/repos"
VARIABLE = "gpu_nvidia_repo_base_url"
URL_PREFIX = (
    "{{ gpu_nvidia_repo_base_url }}/ubuntu{{ ubuntu_major }}{{ ubuntu_minor }}/x86_64/"
)


def _flatten(tasks):
    for task in tasks or []:
        yield task
        for key in ("block", "rescue", "always"):
            yield from _flatten(task.get(key, []))


def _downloads() -> list[dict]:
    """Every get_url task of the device setup, with the block vars it sees."""
    found = []

    def visit(tasks, inherited):
        for task in tasks or []:
            scope = {**inherited, **task.get("vars", {})}
            if "ansible.builtin.get_url" in task or "get_url" in task:
                found.append({"task": task, "vars": scope})
            for key in ("block", "rescue", "always"):
                visit(task.get(key), scope)

    visit(yaml.safe_load(DEVICE_SETUP.read_text()), {})
    return found


def _render(template: str, **variables) -> str:
    return (
        Environment(undefined=StrictUndefined).from_string(template).render(**variables)
    )


def _items(download: dict) -> list[dict]:
    """The loop items of a download task, rendered from its loop expression and block vars."""
    task = download["task"]
    loop = task.get("loop")
    if loop is None:
        return [{}]
    if isinstance(loop, list):
        return loop
    expression = loop.strip()
    assert expression.startswith("{{") and expression.endswith("}}"), loop
    environment = Environment(undefined=StrictUndefined)
    return environment.compile_expression(expression[2:-2].strip())(**download["vars"])


def _rendered(root: str) -> dict[str, str]:
    """{url: checksum} of every NVIDIA download the role makes, rendered with ``root``."""
    rendered = {}
    for download in _downloads():
        spec = (
            download["task"].get("ansible.builtin.get_url")
            or download["task"]["get_url"]
        )
        for item in _items(download):
            variables = {
                VARIABLE: root,
                "ubuntu_major": "26",
                "ubuntu_minor": "04",
                "nvidia_container_toolkit_version": "1.19.1-1",
                "item": item,
            }
            url = _render(spec["url"], **variables)
            assert url not in rendered, url
            rendered[url] = _render(spec["checksum"], **variables)
    return rendered


def _locked_nvidia(path: Path) -> dict[str, str]:
    inputs = json.loads(path.read_bytes())["inputs"]
    return {
        item["url"]: f"sha256:{item['sha256']}"
        for item in inputs
        if item["url"].startswith(f"{NVIDIA_ROOT}/")
    }


def test_the_repository_root_defaults_to_nvidias_url():
    defaults = yaml.safe_load(GPU_DEFAULTS.read_text())
    assert defaults[VARIABLE] == NVIDIA_ROOT


def test_nothing_committed_but_the_role_default_sets_the_repository_root():
    """No inventory, variable file, overlay, playbook or other role file sets the root, and no build
    script passes it, so every committed build (a platform build takes no extra-vars overlay) uses NVIDIA's.
    """
    setters = []
    for path in sorted(GUEST.rglob("*.yml")):
        if re.search(rf"(?m)^\s*{VARIABLE}\s*:", path.read_text()):
            setters.append(path.relative_to(ROOT).as_posix())
    assert setters == ["ansible/guest/roles/gpu/defaults/main.yml"]
    checkpoint = ROOT / "guest-tools/scripts/build-checkpoint.py"
    for path in rglob_following_links(ROOT / "guest-tools"):
        if path.is_file() and path.suffix in {".py", ".sh", ".yml", ".json"}:
            if path == checkpoint:
                continue
            assert VARIABLE not in path.read_text(errors="replace"), path
    # The keyed GPU checkpoint's tool names it exactly once, as one of the variables whose resolved
    # value its key binds (KEYED_VARIABLES); it reads the value Ansible resolved and never passes or sets it.
    text = checkpoint.read_text()
    assert text.count(VARIABLE) == 1
    assert f'    "{VARIABLE}",\n' in text
    start = text.index("KEYED_VARIABLES = (")
    assert f'"{VARIABLE}"' in text[start : text.index("\n)\n", start)]


def test_every_nvidia_download_names_the_root_and_keeps_its_locked_checksum():
    downloads = _downloads()
    assert [d["task"]["name"] for d in downloads] == [
        "Download keyring",
        "Download exact NVIDIA driver package closure",
        "Download exact NVIDIA Container Toolkit packages",
    ]
    for download in downloads:
        spec = download["task"]["ansible.builtin.get_url"]
        assert spec["url"].startswith(URL_PREFIX), spec["url"]
        assert re.fullmatch(
            r"sha256:([0-9a-f]{64}|\{\{ item\.sha256 \}\})", spec["checksum"]
        )
    assert "developer.download.nvidia.com" not in DEVICE_SETUP.read_text()
    # Rendered with the committed default, the role's downloads are exactly the lock's 30 NVIDIA
    # entries, URL and digest; both GPU locks carry the same set.
    defaults = yaml.safe_load(GPU_DEFAULTS.read_text())
    for lock in GPU_LOCKS:
        locked = _locked_nvidia(lock)
        assert len(locked) == 30
        assert _rendered(defaults[VARIABLE]) == locked


def test_a_mirror_root_changes_only_where_the_bytes_come_from():
    mirror = "http://10.0.0.1:8080/nvidia/cuda/repos"
    official = _rendered(NVIDIA_ROOT)
    mirrored = _rendered(mirror)
    assert len(mirrored) == len(official) == 30
    assert mirrored == {
        url.replace(NVIDIA_ROOT, mirror, 1): checksum
        for url, checksum in official.items()
    }


# --- the role's real download task under ansible-playbook, against a local mirror ------------------


class _Mirror:
    """A local HTTP server for one directory tree that records every request path."""

    def __init__(self, directory: Path):
        self.requests: list[str] = []
        mirror = self

        class Handler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002 - the base class's name
                mirror.requests.append(self.path)

        self.server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), functools.partial(Handler, directory=str(directory))
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=10)

    @property
    def root(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/nvidia/cuda/repos"


def _closure_play(work: Path, root: str, filename: str, sha256: str) -> list[dict]:
    """The role's closure download task, verbatim but for its destination, on one locked deb."""
    (download,) = [
        d
        for d in _downloads()
        if d["task"]["name"] == "Download exact NVIDIA driver package closure"
    ]
    spec = dict(download["task"]["ansible.builtin.get_url"])
    assert spec["dest"] == "/tmp/{{ item.filename }}"
    spec["dest"] = str(work / "downloads") + "/{{ item.filename }}"
    task = {
        "name": download["task"]["name"],
        "ansible.builtin.get_url": spec,
        "loop": download["task"]["loop"],
    }
    variables = {
        VARIABLE: root,
        "ubuntu_major": "26",
        "ubuntu_minor": "04",
        "nvidia_locked_packages": [
            {"name": "libnvidia-test", "filename": filename, "sha256": sha256}
        ],
        "nvidia_support_locked_packages": [],
    }
    return [
        {
            "name": "mirrored NVIDIA download",
            "hosts": "host",
            "gather_facts": False,
            "vars": variables,
            "tasks": [task],
        }
    ]


def _ansible(work: Path, plays: list[dict]) -> subprocess.CompletedProcess:
    (work / "inventory").write_text(
        "[host]\nlocalhost ansible_connection=local ansible_python_interpreter=auto_silent\n"
    )
    (work / "ansible.cfg").write_text("[defaults]\nretry_files_enabled = False\n")
    playbook = work / "playbook.yml"
    playbook.write_text(yaml.safe_dump(plays, sort_keys=False))
    return subprocess.run(
        ["ansible-playbook", "-i", str(work / "inventory"), str(playbook)],
        cwd=work,
        env={
            **os.environ,
            "ANSIBLE_CONFIG": str(work / "ansible.cfg"),
            "ANSIBLE_LOCAL_TEMP": str(work / "local-tmp"),
            "ANSIBLE_NOCOLOR": "1",
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_a_mirrored_download_is_checked_against_the_lock_and_stale_bytes_are_refused(
    tmp_path,
):
    gate.require_tools("ansible-playbook")
    filename = "libnvidia-test_595.71.05-1ubuntu1_amd64.deb"
    served = tmp_path / "mirror/nvidia/cuda/repos/ubuntu2604/x86_64" / filename
    served.parent.mkdir(parents=True)
    old, new = b"the bytes the lock named before\n", b"the bytes NVIDIA serves now\n"
    sha = {data: hashlib.sha256(data).hexdigest() for data in (old, new)}
    target = tmp_path / "work/downloads" / filename
    path = f"/nvidia/cuda/repos/ubuntu2604/x86_64/{filename}"
    with _Mirror(tmp_path / "mirror") as mirror:
        cases = (
            # the mirror serves the locked bytes: accepted
            ("fill", old, sha[old], 0),
            # the lock moved to a new digest at the same URL, the mirror still serves the old bytes
            ("stale", old, sha[new], 2),
            # the mirror refetched the URL (evicted, then filled from upstream): accepted
            ("refetched", new, sha[new], 0),
        )
        for label, data, locked, expected_rc in cases:
            work = tmp_path / "work"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            served.write_bytes(data)
            before = len(mirror.requests)
            result = _ansible(work, _closure_play(work, mirror.root, filename, locked))
            output = result.stdout + result.stderr
            failures = [line for line in output.splitlines() if "FAILED!" in line]
            assert result.returncode == expected_rc, (label, failures, output[-2000:])
            assert mirror.requests[before:] == [path], label
            if expected_rc == 0:
                assert target.read_bytes() == data, label
            else:
                assert "checksum" in output.lower(), output
                assert not target.exists(), label
