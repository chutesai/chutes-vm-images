"""The build-host package cache, with the real apt-get, apt-helper and dpkg-deb.

apt 3.2.0 checks only the size of a .deb already in its archive directory, so the cache's seed
deletes a planted file before apt runs and the copy-back stores only files that pass. Skipped
without apt or dpkg-deb (``CHUTES_REQUIRE_TOOLING``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "guest-tools/scripts/apt-archive-cache.py"
APT_HELPER = Path("/usr/lib/apt/apt-helper")
PROBE = ("chutes-cache-probe", "1:1.0-1", "all")
PROBE_ARCHIVE = "chutes-cache-probe_1%3a1.0-1_all.deb"


def _require_apt():
    missing = [
        tool for tool in ("apt-get", "dpkg-deb") if shutil.which(tool) is None
    ] + ([str(APT_HELPER)] if not APT_HELPER.exists() else [])
    if missing:
        reason = f"{', '.join(missing)} unavailable"
        if os.environ.get("CHUTES_REQUIRE_TOOLING"):
            pytest.fail(f"{reason} (CHUTES_REQUIRE_TOOLING is set)")
        pytest.skip(reason)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_deb(
    tmp_path: Path, name: str, control: dict[str, str], payload: str
) -> Path:
    tree = tmp_path / f"pkg-{name}"
    (tree / "DEBIAN").mkdir(parents=True)
    (tree / "DEBIAN/control").write_text(
        "".join(f"{key}: {value}\n" for key, value in control.items())
        + "Maintainer: Probe <probe@example.invalid>\nDescription: build-host cache probe\n"
    )
    (tree / "usr/share/chutes-cache-probe").mkdir(parents=True)
    (tree / "usr/share/chutes-cache-probe" / name).write_text(payload * 200)
    output = tmp_path / "repo" / f"{name}.deb"
    subprocess.run(
        ["dpkg-deb", "--root-owner-group", "-Zgzip", "--build", str(tree), str(output)],
        check=True,
        capture_output=True,
    )
    return output


@pytest.fixture
def apt_root(tmp_path, monkeypatch):
    _require_apt()
    (tmp_path / "repo").mkdir()
    probe = _build_deb(
        tmp_path,
        "probe",
        {"Package": PROBE[0], "Version": PROBE[1], "Architecture": PROBE[2]},
        "probe",
    )
    # Another genuine archive the index does not list.
    unlisted = _build_deb(
        tmp_path,
        "unlisted",
        {"Package": "chutes-cache-unlisted", "Version": "1.0", "Architecture": "all"},
        "unlisted",
    )
    packages = (
        f"Package: {PROBE[0]}\nVersion: {PROBE[1]}\nArchitecture: {PROBE[2]}\n"
        "Maintainer: Probe <probe@example.invalid>\n"
        f"Filename: ./{probe.name}\nSize: {probe.stat().st_size}\n"
        f"SHA256: {_sha256(probe)}\nDescription: build-host cache probe\n\n"
    )
    (tmp_path / "repo/Packages").write_text(packages)
    index = tmp_path / "repo/Packages"
    (tmp_path / "repo/Release").write_text(
        "Origin: chutes-cache\nLabel: chutes-cache\nSuite: cache\nCodename: cache\n"
        "Architectures: amd64 all\nDate: Thu, 01 Jan 2026 00:00:00 UTC\nSHA256:\n"
        f" {_sha256(index)} {index.stat().st_size} Packages\n"
    )
    root = tmp_path / "root"
    for directory in (
        "etc/apt/apt.conf.d",
        "etc/apt/preferences.d",
        "etc/apt/sources.list.d",
        "var/lib/apt/lists/partial",
        "var/cache/apt/archives/partial",
        "var/lib/dpkg",
    ):
        (root / directory).mkdir(parents=True)
    (root / "var/lib/dpkg/status").write_text("")
    # [trusted=yes]: this fixture tests the tool's hash check, not apt's signature check.
    (root / "etc/apt/sources.list").write_text(
        f"deb [trusted=yes] copy:{tmp_path / 'repo'} ./\n"
    )
    config = tmp_path / "apt.conf"
    config.write_text(
        f'Dir "{root}/";\nDir::State::status "{root}/var/lib/dpkg/status";\n'
        'Debug::NoLocking "true";\nAPT::Architecture "amd64";\n'
        'APT::Architectures { "amd64"; };\n'
    )
    monkeypatch.setenv("APT_CONFIG", str(config))
    monkeypatch.setenv("LC_ALL", "C")
    subprocess.run(["apt-get", "-q", "update"], check=True, capture_output=True)
    for cache_file in (root / "var/cache/apt").glob("*.bin"):
        cache_file.unlink()

    class AptRoot:
        archives = root / "var/cache/apt/archives"
        apt_cache = root / "var/cache/apt"
        genuine = probe
        other = unlisted

    return AptRoot()


def _tool(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-B", str(TOOL), *args],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ,
    )


def _download(apt_root) -> str:
    result = subprocess.run(
        [
            "apt-get",
            "install",
            "--download-only",
            "-y",
            "--no-install-recommends",
            PROBE[0],
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _flipped_copy(source: Path, destination: Path) -> None:
    data = bytearray(source.read_bytes())
    data[len(data) // 2] ^= 1
    destination.write_bytes(bytes(data))


def test_apt_alone_uses_a_planted_same_size_archive(apt_root):
    # The premise, against the fixture repository: apt checks the size of a file already in
    # its archive directory, not its hash, and does not fetch it again.
    planted = apt_root.archives / PROBE_ARCHIVE
    _flipped_copy(apt_root.genuine, planted)
    assert planted.stat().st_size == apt_root.genuine.stat().st_size

    output = _download(apt_root)

    assert "Need to get 0 B" in output
    assert _sha256(planted) != _sha256(apt_root.genuine)


def test_the_seed_deletes_a_planted_same_size_archive_so_apt_fetches_and_checks_it(
    apt_root, tmp_path
):
    cache = tmp_path / "cache"
    cache.mkdir()
    _flipped_copy(apt_root.genuine, cache / PROBE_ARCHIVE)
    shutil.copy(apt_root.other, cache / "chutes-cache-unlisted_1.0_all.deb")
    _tool("pack", "--cache", str(cache), "--output", str(tmp_path / "seed.tar"))

    seed = _tool(
        "seed",
        "--tar",
        str(tmp_path / "seed.tar"),
        "--archives",
        str(apt_root.archives),
    )

    assert "2 cached archives, kept 0, deleted 2" in seed.stdout
    assert sorted(path.name for path in apt_root.archives.iterdir()) == ["partial"]
    # The tool's apt calls left no on-disk package cache behind.
    assert not list(apt_root.apt_cache.glob("*.bin"))

    output = _download(apt_root)

    assert "Get:1 copy:" in output
    assert _sha256(apt_root.archives / PROBE_ARCHIVE) == _sha256(apt_root.genuine)


def test_a_good_cached_archive_is_used_under_its_own_name(apt_root, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    shutil.copy(apt_root.genuine, cache / "not-the-archive-name.deb")
    _tool("pack", "--cache", str(cache), "--output", str(tmp_path / "seed.tar"))
    seed = _tool(
        "seed",
        "--tar",
        str(tmp_path / "seed.tar"),
        "--archives",
        str(apt_root.archives),
    )
    assert "1 cached archives, kept 1, deleted 0" in seed.stdout
    assert not list(apt_root.apt_cache.glob("*.bin"))

    output = _download(apt_root)

    assert "Need to get 0 B" in output
    assert _sha256(apt_root.archives / PROBE_ARCHIVE) == _sha256(apt_root.genuine)


def test_the_copy_back_stores_only_archives_that_pass(apt_root, tmp_path):
    _download(apt_root)  # apt fetches the genuine archive
    for cache_file in apt_root.apt_cache.glob("*.bin"):
        cache_file.unlink()
    _flipped_copy(apt_root.genuine, apt_root.archives / "planted_1_all.deb")
    shutil.copy(apt_root.other, apt_root.archives / "chutes-cache-unlisted_1.0_all.deb")

    check = _tool("check", "--archives", str(apt_root.archives))
    manifest = json.loads(check.stdout)
    assert [item["source"] for item in manifest["files"]] == [PROBE_ARCHIVE]
    assert manifest["skipped"] == {"sha256 not in the signed index": 2}
    assert not list(apt_root.apt_cache.glob("*.bin"))
    (tmp_path / "check.json").write_text(check.stdout)
    cache = tmp_path / "cache"
    cache.mkdir()

    store = _tool(
        "store",
        "--from",
        str(apt_root.archives),
        "--manifest",
        str(tmp_path / "check.json"),
        "--cache",
        str(cache),
    )

    assert "stored 1, already cached 0, refused 0" in store.stdout
    assert sorted(path.name for path in cache.iterdir()) == [PROBE_ARCHIVE]
    assert _sha256(cache / PROBE_ARCHIVE) == _sha256(apt_root.genuine)
