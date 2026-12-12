"""Temporary NVIDIA index recovery preserves authenticated package records."""

import hashlib
import subprocess

import pytest
from chutes.host import setup


@pytest.fixture
def index_files(tmp_path):
    filenames = (
        "nvidia-firmware_615.71.09nvidia-headless-no-dkms-open_615.71.09-2ubuntu1_amd64.deb",
        "nvidia-headless-no-dkms_615.71.09-2ubuntu1_amnvidia-headless-open_615.nvidia-headless_615.71.09-2ubuntu1_amd64.deb",
        "nvidia-kernel-common_615.nvidia-kernel-source-open_615.71.09-2ubuntu1_amd64.deb",
        "nvidia-kernel-source_615.71.09-2ubuntu1_amd64nvidia-kernel-source_615.nvidia-modprobe_615.71.09nvidia-open_615.71.09-2ubuntu1_amd64.deb",
        "nvidia-xconfig_615.71.09-nvlink5_615.71.09-2ubuntu1_amd64.deb",
    )
    hashes = "\n".join(
        f"{label}: {hashlib.new(algorithm, b'').hexdigest()}"
        for label, algorithm in (
            ("MD5sum", "md5"),
            ("SHA1", "sha1"),
            ("SHA256", "sha256"),
            ("SHA512", "sha512"),
        )
    )
    bad = [f"Filename: ./{name}\nSize: 0\n{hashes}".encode() for name in filenames]
    valid = (
        b"Package: nvidia-headless-open\nVersion: 595.71.05-1ubuntu1\n"
        b"Architecture: amd64\nFilename: ./driver.deb\nSize: 123\n"
        b"SHA256: " + b"a" * 64 + b"\nDescription: retain this\n continuation"
    )
    packages = tmp_path / "Packages"
    release = tmp_path / "InRelease"

    def write(data):
        packages.write_bytes(data)
        release.write_text(
            "SHA256:\n"
            f" {hashlib.sha256(data).hexdigest()} {len(data)} Packages\n"
            "Acquire-By-Hash: no\n"
        )

    write(b"\n\n".join([valid, *bad, valid, b""]))
    return packages, release, valid, bad, write


def test_removes_only_known_records_and_preserves_valid_bytes(index_files):
    packages, release, valid, _, _ = index_files
    setup._filter_nvidia_packages_index(packages, release)
    assert packages.read_bytes() == b"\n\n".join([valid, valid, b""])
    assert packages.stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("change", ["content", "size", "hash", "section"])
def test_rejects_mismatch_with_authenticated_metadata(index_files, change):
    packages, release, _, _, _ = index_files
    if change == "content":
        packages.write_bytes(packages.read_bytes().replace(b"driver.deb", b"evil.deb"))
    else:
        data = release.read_text()
        if change == "size":
            data = data.replace(f" {packages.stat().st_size} Packages", " 0 Packages")
        elif change == "hash":
            data = data.replace(
                hashlib.sha256(packages.read_bytes()).hexdigest(), "b" * 64
            )
        else:
            data = data.replace("SHA256:", "SHA1:")
        release.write_text(data)
    before = packages.read_bytes()
    with pytest.raises(RuntimeError):
        setup._filter_nvidia_packages_index(packages, release)
    assert packages.read_bytes() == before


@pytest.mark.parametrize("change", ["extra", "missing", "duplicate", "different"])
def test_rejects_other_authenticated_corruption(index_files, change):
    packages, release, valid, bad, write = index_files
    if change == "extra":
        bad.append(b"Filename: ./unknown.deb\nSize: 0")
    elif change == "missing":
        bad.pop()
    elif change == "duplicate":
        bad[-1] = bad[0]
    else:
        bad[0] = bad[0].replace(b"Size: 0", b"Size: 123")
    before = b"\n\n".join([valid, *bad, b""])
    write(before)
    with pytest.raises(RuntimeError, match="five known records"):
        setup._filter_nvidia_packages_index(packages, release)
    assert packages.read_bytes() == before


def test_accepts_upstream_fix_without_rewriting(index_files):
    packages, release, valid, _, write = index_files
    write(valid + b"\n\n")
    before = packages.stat().st_ino
    setup._filter_nvidia_packages_index(packages, release)
    assert packages.read_bytes() == valid + b"\n\n"
    assert packages.stat().st_ino == before


def test_authenticates_before_filtering_and_rebuilds_cache(monkeypatch):
    events = []

    def run(command):
        events.append(command)
        if len(events) == 1:
            raise subprocess.CalledProcessError(100, command)

    monkeypatch.setattr(setup, "_run", run)
    monkeypatch.setattr(
        setup, "_filter_nvidia_packages_index", lambda *args: events.append("filter")
    )
    setup._update_package_index(nvidia_index_recovery=True)
    assert "pkgCacheFile::Generate=false" in events[1]
    assert "APT::Update::Error-Mode=any" in events[1]
    assert events[2:] == ["filter", ["apt-cache", "gencaches"]]
    assert not any(
        "insecure" in str(event).lower() or "unauthenticated" in str(event).lower()
        for event in events
    )


def test_failed_authenticated_refresh_does_not_filter(monkeypatch):
    events = []

    def run(command):
        events.append(command)
        raise subprocess.CalledProcessError(100, command)

    monkeypatch.setattr(setup, "_run", run)
    monkeypatch.setattr(
        setup,
        "_filter_nvidia_packages_index",
        lambda *args: pytest.fail("must not filter"),
    )
    with pytest.raises(subprocess.CalledProcessError):
        setup._update_package_index(nvidia_index_recovery=True)
    assert len(events) == 2


@pytest.mark.parametrize("recovery,code", [(False, 100), (True, 1)])
def test_does_not_recover_outside_scope(monkeypatch, recovery, code):
    events = []

    def run(command):
        events.append(command)
        raise subprocess.CalledProcessError(code, command)

    monkeypatch.setattr(setup, "_run", run)
    with pytest.raises(subprocess.CalledProcessError):
        setup._update_package_index(nvidia_index_recovery=recovery)
    assert len(events) == 1


def test_healthy_update_does_not_use_recovery(monkeypatch):
    commands = []
    monkeypatch.setattr(setup, "_run", commands.append)
    setup._update_package_index(nvidia_index_recovery=True)
    assert len(commands) == 1
    assert commands[0][-1] == "update"
