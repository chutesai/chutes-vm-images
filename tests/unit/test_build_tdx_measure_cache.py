"""build-tdx-measure.sh's opt-in binary cache (--cache-dir), with a stub docker.

The script runs from a copy in a temporary repository layout, with a stub ``docker`` first on PATH
that "builds" by writing an executable into the target volume and logs every call.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "guest-tools/scripts/build-tdx-measure.sh"
PLAYBOOK = ROOT / "ansible/guest/playbooks/cpu-tee-vm.yml"
BUILD_TASK = "Build the pinned offline TDX measurement tool"
LOG_TASK = "Log the TDX measurement tool's cache result and sha256"
LINE = re.compile(
    r"^TDX-MEASURE-CACHE (hit|miss) key=([0-9a-f]{64}) sha256=([0-9a-f]{64})( stored (\S+))?$",
    re.M,
)

STUB_DOCKER = r"""#!/bin/bash
# stub docker: log the call; "cargo build" writes an executable into the --volume <dir>:/target
echo "docker $*" >> "$STUB_DOCKER_LOG"
target=
prev=
for a in "$@"; do
  if [ "$prev" = --volume ] && [[ $a == *:/target ]]; then target=${a%:/target}; fi
  prev=$a
done
[ -n "$target" ] || { echo "stub docker: no /target volume" >&2; exit 2; }
mkdir -p "$target/release"
printf '#!/bin/sh\necho stub tdx-measure build %s\n' "${STUB_BUILD_ID:-1}" > "$target/release/tdx-measure"
chmod 0755 "$target/release/tdx-measure"
"""


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    scripts = root / "guest-tools/scripts"
    source = root / "guest-tools/tdx-measure"
    scripts.mkdir(parents=True)
    (source / "src").mkdir(parents=True)
    (source / "cli/src").mkdir(parents=True)
    shutil.copy2(SCRIPT, scripts / "build-tdx-measure.sh")
    (source / "CHUTES-UPSTREAM.md").write_text("# vendoring record\n")
    (source / "Cargo.toml").write_text('[package]\nname = "tdx-measure"\n')
    (source / "Cargo.lock").write_text("# lock\n")
    (source / "src/acpi.rs").write_text('const CONTAINER_NAME: &str = "x";\n')
    (source / "cli/Cargo.toml").write_text('[package]\nname = "tdx-measure-cli"\n')
    (source / "cli/src/main.rs").write_text("fn main() {}\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(STUB_DOCKER)
    docker.chmod(0o755)
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    return root


def _run(repo: Path, *args: str, path_prefix: Path | None = None, build_id: str = "1"):
    tmp = repo.parent
    path = [str(tmp / "bin"), "/usr/bin", "/bin"]
    if path_prefix is not None:
        path.insert(0, str(path_prefix))
    env = {
        "PATH": os.pathsep.join(path),
        "HOME": str(tmp),
        "LC_ALL": "C",
        "STUB_DOCKER_LOG": str(tmp / "docker.log"),
        "STUB_BUILD_ID": build_id,
        "TMPDIR": str(tmp),
    }
    return subprocess.run(
        ["bash", str(repo / "guest-tools/scripts/build-tdx-measure.sh"), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def _builds(repo: Path) -> int:
    log = repo.parent / "docker.log"
    return len(log.read_text().splitlines()) if log.exists() else 0


def _output(repo: Path) -> Path:
    return repo / "guest-tools/tdx-measure/target/chutes/tdx-measure"


def _cached(repo: Path, *, build_id: str = "1", **kwargs):
    cache = repo.parent / "cache"
    result = _run(
        repo, "--cache-dir", str(cache), str(_output(repo)), build_id=build_id, **kwargs
    )
    match = LINE.search(result.stdout)
    return result, match


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_without_cache_dir_the_build_uses_no_cache(repo):
    result = _run(repo, str(_output(repo)))
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{_output(repo)}\n"  # no cache line, nothing else printed
    assert _builds(repo) == 1
    assert (
        "cargo build --locked --release --manifest-path cli/Cargo.toml"
        in (repo.parent / "docker.log").read_text()
    )
    assert (
        _output(repo).with_name("tdx-measure.sha256").read_text()
        == _sha(_output(repo)) + "\n"
    )
    assert not list((repo.parent / "cache").iterdir())
    # Without an OUTPUT argument the script installs at its default path.
    _output(repo).unlink()
    assert _run(repo).returncode == 0 and _output(repo).is_file()


def test_a_miss_builds_and_stores_then_a_hit_installs_the_kept_binary_without_building(
    repo,
):
    cache = repo.parent / "cache"
    miss, line = _cached(repo)
    assert miss.returncode == 0, miss.stderr
    assert line and line.group(1) == "miss", miss.stdout
    key, digest = line.group(2), line.group(3)
    assert line.group(5) == str(cache / key)
    assert _builds(repo) == 1
    assert sorted(p.name for p in cache.iterdir()) == [key]  # no temporary left
    entry = cache / key
    assert sorted(p.name for p in entry.iterdir()) == [
        "tdx-measure",
        "tdx-measure.sha256",
    ]
    assert (entry / "tdx-measure.sha256").read_text() == digest + "\n"
    assert _sha(entry / "tdx-measure") == digest == _sha(_output(repo))
    assert os.stat(entry / "tdx-measure").st_mode & 0o777 == 0o755

    _output(repo).unlink()
    hit, line = _cached(repo, build_id="2")  # a build now would produce other bytes
    assert hit.returncode == 0, hit.stderr
    assert line and line.groups()[:3] == ("hit", key, digest), hit.stdout
    assert _builds(repo) == 1  # no docker call
    assert _sha(_output(repo)) == digest
    assert _output(repo).with_name("tdx-measure.sha256").read_text() == digest + "\n"
    assert hit.stdout.splitlines()[-1] == str(_output(repo))


def _key(repo: Path, **kwargs) -> str:
    result, line = _cached(repo, **kwargs)
    assert result.returncode == 0, result.stderr
    return line.group(2)


@pytest.mark.parametrize(
    "change",
    [
        "a source file's bytes",
        "a new source file",
        "a renamed source file",
        "a symlink",
        "the script",
        "the architecture",
    ],
)
def test_each_key_part_changes_the_key(repo, tmp_path, change):
    base = _key(repo)
    assert _key(repo) == base  # deterministic: the same inputs hit the same entry
    source = repo / "guest-tools/tdx-measure"
    prefix = None
    if change == "a source file's bytes":
        (source / "src/acpi.rs").write_text('const CONTAINER_NAME: &str = "y";\n')
    elif change == "a new source file":
        (source / "src/new.rs").write_text("\n")
    elif change == "a renamed source file":
        (source / "cli/src/main.rs").rename(source / "cli/src/lib.rs")
    elif change == "a symlink":
        (source / "src/link.rs").symlink_to("acpi.rs")
    elif change == "the script":
        script = repo / "guest-tools/scripts/build-tdx-measure.sh"
        script.write_text(script.read_text() + "# changed\n")
    else:
        prefix = tmp_path / "arch"
        prefix.mkdir()
        uname = prefix / "uname"
        uname.write_text(
            '#!/bin/bash\n[ "$1" = -m ] && { echo aarch64; exit 0; }\nexec /usr/bin/uname "$@"\n'
        )
        uname.chmod(0o755)
    other = _key(repo, path_prefix=prefix)
    assert other != base, change


def test_target_is_not_part_of_the_key(repo):
    base = _key(repo)
    target = repo / "guest-tools/tdx-measure/target"
    (target / "release").mkdir(parents=True, exist_ok=True)
    (target / "release/leftover").write_text("x")
    assert _key(repo) == base


@pytest.mark.parametrize(
    "damage",
    [
        "a wrong stored sha256",
        "a tampered binary",
        "a malformed stored sha256",
        "no stored sha256",
    ],
)
def test_a_kept_binary_is_used_only_if_it_matches_its_stored_sha256(repo, damage):
    first, line = _cached(repo)
    assert first.returncode == 0 and line.group(1) == "miss"
    entry = Path(line.group(5))
    if damage == "a wrong stored sha256":
        (entry / "tdx-measure.sha256").write_text("0" * 64 + "\n")
    elif damage == "a tampered binary":
        with (entry / "tdx-measure").open("ab") as handle:
            handle.write(b"# tampered\n")
    elif damage == "a malformed stored sha256":
        (entry / "tdx-measure.sha256").write_text("not a digest\n")
    else:
        (entry / "tdx-measure.sha256").unlink()
    _output(repo).unlink()
    _output(repo).with_name("tdx-measure.sha256").unlink()
    result, line = _cached(repo)
    assert result.returncode != 0 and line is None, result.stdout
    assert "TDX-MEASURE-CACHE refused" in result.stderr
    assert _builds(repo) == 1  # refused, never rebuilt
    # Nothing is installed: no binary and no digest at the output.
    assert not _output(repo).exists()
    assert not _output(repo).with_name("tdx-measure.sha256").exists()


def test_the_cache_directory_must_exist(repo):
    result = _run(repo, "--cache-dir", str(repo.parent / "absent"), str(_output(repo)))
    assert result.returncode != 0 and "is not a directory" in result.stderr
    assert _builds(repo) == 0
    assert _run(repo, "--cache-dir").returncode != 0


def test_a_miss_stores_atomically(repo, tmp_path):
    """A store that fails half-way leaves no entry (the copy is made and checked in a temporary
    directory renamed into place last), and a temporary left by a killed build is never used.
    """
    cache = repo.parent / "cache"
    failing = tmp_path / "failing"
    failing.mkdir()
    stub = failing / "sha256sum"
    stub.write_text(
        "#!/bin/bash\n"
        f'for a in "$@"; do case "$a" in {cache}/*) echo "stub: no hashing in the cache" >&2; exit 1;; esac; done\n'
        'exec /usr/bin/sha256sum "$@"\n'
    )
    stub.chmod(0o755)
    result, line = _cached(repo, path_prefix=failing)
    assert result.returncode != 0 and line is None
    assert _builds(repo) == 1
    assert list(cache.iterdir()) == []  # no entry and no temporary directory

    key = _key(repo)  # the next build is a miss and stores
    assert _builds(repo) == 2
    shutil.rmtree(cache / key)
    leftover = cache / f".tmp-{key}.killed"
    leftover.mkdir()
    (leftover / "tdx-measure").write_text("#!/bin/sh\necho partial\n")
    (leftover / "tdx-measure.sha256").write_text(
        hashlib.sha256(b"#!/bin/sh\necho partial\n").hexdigest() + "\n"
    )
    again, line = _cached(repo)
    assert again.returncode == 0 and line.group(1) == "miss" and line.group(2) == key
    assert _builds(repo) == 3
    assert (cache / key / "tdx-measure").read_text() != "#!/bin/sh\necho partial\n"


def _render_argv(variables: dict) -> list[str]:
    plays = yaml.safe_load(PLAYBOOK.read_text())
    (task,) = [
        task
        for play in plays
        for task in play.get("tasks", [])
        if task.get("name") == BUILD_TASK
    ]
    expression = task["ansible.builtin.command"]["argv"]
    inner = expression.strip()
    assert inner.startswith("{{") and inner.endswith("}}")
    return Environment().compile_expression(inner[2:-2].strip())(**variables)


def test_the_playbook_passes_the_cache_only_with_tdx_measure_cache_dir():
    repo_root = "/srv/build/src/chutes-vm-images"
    default = [
        "bash",
        f"{repo_root}/guest-tools/scripts/build-tdx-measure.sh",
        f"{repo_root}/guest-tools/tdx-measure/target/chutes/tdx-measure",
    ]
    assert _render_argv({"repo_root": repo_root}) == default
    assert (
        _render_argv({"repo_root": repo_root, "tdx_measure_cache_dir": ""}) == default
    )
    assert _render_argv(
        {"repo_root": repo_root, "tdx_measure_cache_dir": "/cache/tdx-measure"}
    ) == [default[0], default[1], "--cache-dir", "/cache/tdx-measure", default[2]]
    plays = yaml.safe_load(PLAYBOOK.read_text())
    (play,) = [p for p in plays if any(t.get("name") == BUILD_TASK for t in p["tasks"])]
    names = [task["name"] for task in play["tasks"]]
    log = play["tasks"][names.index(BUILD_TASK) + 1]
    assert log["name"] == LOG_TASK
    assert log["when"] == [
        "(tee_type | default('tdx')) == 'tdx'",
        "(provider | default('')) != 'gcp'",
        "(tdx_measure_cache_dir | default('')) | length > 0",
    ]
    assert log["ansible.builtin.debug"] == {
        "msg": "{{ _tdx_measure_build.stdout_lines | select('match', '^TDX-MEASURE-CACHE ') | list }}"
    }
    assert names[names.index(BUILD_TASK) + 2] == (
        "Predict the complete Model-B TDX direct-boot matrix offline"
    )
