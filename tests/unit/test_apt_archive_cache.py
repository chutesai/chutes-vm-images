"""The build-host package cache's own check of every archive.

apt checks only the size of a .deb already in its archive directory (apt 3.2.0 installs a
same-size file with one byte changed), so ``guest-tools/scripts/apt-archive-cache.py`` keeps a
cached file only when its SHA256 is the trusted index's for the package, version and
architecture its control data names. apt-get, apt-helper and dpkg-deb are recording stand-ins.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import stat
import tarfile
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "guest-tools/scripts/apt-archive-cache.py"
)
spec = importlib.util.spec_from_file_location("apt_archive_cache", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

HELLO = ("hello", "2.10-5build1", "amd64")
VIM = ("vim-tiny", "2:9.1.2141-1ubuntu4.9", "amd64")
TZDATA = ("tzdata", "2026c-0ubuntu0.26.04.1", "all")


def fake_deb(package: str, version: str, architecture: str, payload: str = "") -> bytes:
    """A stand-in archive: the fake dpkg-deb reads its control lines."""
    return (
        "FAKE-DEB\n"
        f"Package: {package}\nVersion: {version}\nArchitecture: {architecture}\n\n"
        f"{payload or package + version}\n"
    ).encode()


def flipped(data: bytes) -> bytes:
    """The same bytes with one byte changed: same size, other hash."""
    middle = len(data) // 2
    return data[:middle] + bytes([data[middle] ^ 1]) + data[middle + 1 :]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index_record(fields, data: bytes, **override) -> str:
    package, version, architecture = fields
    record = {
        "Package": package,
        "Version": version,
        "Architecture": architecture,
        "Filename": f"pool/main/{package[0]}/{package}/{package}_{version.split(':')[-1]}_{architecture}.deb",
        "Size": str(len(data)),
        "SHA256": sha256(data),
    }
    record.update(override)
    lines = [f"{key}: {value}" for key, value in record.items()]
    # A multi-line field between the read fields (Description continuation lines).
    lines.insert(3, "Description: a package\n with a continuation line")
    return "\n".join(lines) + "\n\n"


@pytest.fixture
def tools(tmp_path, monkeypatch):
    """apt-get, apt-helper and dpkg-deb stand-ins that record every call."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.log"
    index = tmp_path / "lists" / "mirror_dists_resolute_main_binary-amd64_Packages"
    index.parent.mkdir()
    index.write_text("")
    scripts = {
        "apt-get": f"""#!/bin/bash
printf 'apt-get %s\\n' "$*" >> {calls}
case " $* " in
  *" indextargets "*) [ -n "${{FAKE_INDEXTARGETS_FAIL:-}}" ] && exit 100
                     cat {index.parent}/targets 2>/dev/null || echo {index} ;;
  *) exit 1 ;;
esac
""",
        "apt-helper": f"""#!/bin/bash
printf 'apt-helper %s\\n' "$*" >> {calls}
[ "$1" = cat-file ] || exit 1
exec cat -- "$2"
""",
        "dpkg-deb": f"""#!/bin/bash
[ "$1" = --field ] || exit 2
printf 'dpkg-deb %s %s\\n' "$(sha256sum < "$2" | cut -d' ' -f1)" "$*" >> {calls}
[ "$(head -n 1 -- "$2")" = FAKE-DEB ] || {{ echo "dpkg-deb: error: not a Debian format archive" >&2; exit 2; }}
sed -n '2,/^$/p' -- "$2" | sed '/^$/d'
""",
    }
    for name, body in scripts.items():
        path = bin_dir / name
        path.write_text(body)
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setattr(module, "APT_HELPER", str(bin_dir / "apt-helper"))

    class Tools:
        def __init__(self):
            self.calls = calls
            self.index = index

        def publish(self, *records: str) -> None:
            self.index.write_text("".join(records))

        def call_lines(self, prefix: str) -> list[str]:
            if not calls.exists():
                return []
            return [
                line
                for line in calls.read_text().splitlines()
                if line.startswith(prefix)
            ]

        def parsed(self) -> set[str]:
            """The SHA256 of every file dpkg-deb read."""
            return {line.split()[1] for line in self.call_lines("dpkg-deb ")}

    return Tools()


def write_cache(cache: Path, files: dict[str, bytes]) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (cache / name).write_bytes(data)


def archives_dir(tmp_path: Path) -> Path:
    archives = tmp_path / "archives"
    (archives / "partial").mkdir(parents=True)
    (archives / "lock").write_bytes(b"")
    return archives


def pack_and_seed(tmp_path, cache, archives, capsys):
    tar_path = tmp_path / "seed.tar"
    assert module.main(["pack", "--cache", str(cache), "--output", str(tar_path)]) == 0
    capsys.readouterr()
    assert (
        module.main(["seed", "--tar", str(tar_path), "--archives", str(archives)]) == 0
    )
    assert not tar_path.exists()  # the seed removes the packed cache
    return capsys.readouterr().out


def debs(archives: Path) -> dict[str, bytes]:
    return {
        path.name: path.read_bytes()
        for path in archives.iterdir()
        if path.name.endswith(".deb")
    }


def test_seed_deletes_a_same_size_corrupted_archive_before_the_install(
    tmp_path, tools, capsys
):
    # The archive under apt's own name, one byte changed, the same size. apt
    # alone would install it; the seed deletes it, and dpkg-deb never parses those bytes.
    genuine = fake_deb(*HELLO)
    corrupted = flipped(genuine)
    assert len(corrupted) == len(genuine) and sha256(corrupted) != sha256(genuine)
    tools.publish(index_record(HELLO, genuine))
    cache = tmp_path / "cache"
    write_cache(cache, {"hello_2.10-5build1_amd64.deb": corrupted})
    archives = archives_dir(tmp_path)

    out = pack_and_seed(tmp_path, cache, archives, capsys)

    assert debs(archives) == {}
    assert "kept 0, deleted 1 (sha256 not in the signed index: 1)" in out
    assert sha256(corrupted) not in tools.parsed()
    # No temporary file of the seed remains in apt's archive directory.
    assert sorted(path.name for path in archives.iterdir()) == ["lock", "partial"]


def test_seed_deletes_an_archive_the_index_does_not_list(tmp_path, tools, capsys):
    tools.publish(index_record(HELLO, fake_deb(*HELLO)))
    cache = tmp_path / "cache"
    write_cache(cache, {"unlisted_1.0_amd64.deb": fake_deb("unlisted", "1.0", "amd64")})
    archives = archives_dir(tmp_path)

    out = pack_and_seed(tmp_path, cache, archives, capsys)

    assert debs(archives) == {}
    assert "kept 0, deleted 1 (sha256 not in the signed index: 1)" in out
    assert tools.parsed() == set()


def test_seed_keeps_a_good_archive_under_apts_own_name_never_its_file_name(
    tmp_path, tools, capsys
):
    hello, vim, tzdata = fake_deb(*HELLO), fake_deb(*VIM), fake_deb(*TZDATA)
    tools.publish(
        index_record(HELLO, hello),
        index_record(VIM, vim),
        index_record(TZDATA, tzdata),
    )
    cache = tmp_path / "cache"
    # The names lie: one names another package, one has no version, one a wrong epoch form.
    write_cache(
        cache,
        {
            "vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb": hello,
            "misnamed.deb": vim,
            "tzdata_2026c_amd64.deb": tzdata,
        },
    )
    archives = archives_dir(tmp_path)

    out = pack_and_seed(tmp_path, cache, archives, capsys)

    assert debs(archives) == {
        "hello_2.10-5build1_amd64.deb": hello,
        "vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb": vim,
        "tzdata_2026c-0ubuntu0.26.04.1_all.deb": tzdata,
    }
    assert "3 cached archives, kept 3, deleted 0" in out
    for name in debs(archives):
        assert stat.S_IMODE((archives / name).stat().st_mode) == 0o644
    assert sorted(path.name for path in archives.iterdir() if path.name[0] == ".") == []


def test_seed_deletes_a_listed_archive_whose_control_names_another_entry(
    tmp_path, tools, capsys
):
    # The bytes are listed, but under another package (or another size): not the index
    # entry of the package and version the file names.
    data = fake_deb(*HELLO)
    tools.publish(
        index_record(("hello-other", "2.10-5build1", "amd64"), data),
        index_record(HELLO, data, Size=str(len(data) + 1)),
    )
    cache = tmp_path / "cache"
    write_cache(cache, {"hello_2.10-5build1_amd64.deb": data})
    archives = archives_dir(tmp_path)

    out = pack_and_seed(tmp_path, cache, archives, capsys)

    assert debs(archives) == {}
    assert "deleted 1 (not the index entry of its package and version: 1)" in out


def test_seed_takes_only_plain_regular_deb_members(tmp_path, tools, capsys):
    good = fake_deb(*HELLO)
    tools.publish(index_record(HELLO, good))
    archives = archives_dir(tmp_path)
    tar_path = tmp_path / "seed.tar"
    with tarfile.open(tar_path, "w") as tar:
        for name in ("../escape.deb", "nested/inner.deb", ".hidden.deb", "notes.txt"):
            member = tarfile.TarInfo(name)
            member.size = len(good)
            tar.addfile(member, io.BytesIO(good))
        link = tarfile.TarInfo("link.deb")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tar.addfile(link)
        directory = tarfile.TarInfo("dir.deb")
        directory.type = tarfile.DIRTYPE
        tar.addfile(directory)
        member = tarfile.TarInfo("plain.deb")
        member.size = len(good)
        tar.addfile(member, io.BytesIO(good))

    assert (
        module.main(["seed", "--tar", str(tar_path), "--archives", str(archives)]) == 0
    )
    out = capsys.readouterr().out

    assert debs(archives) == {"hello_2.10-5build1_amd64.deb": good}
    assert "7 cached archives, kept 1, deleted 6 (not a regular .deb member: 6)" in out
    assert not (tmp_path / "escape.deb").exists()
    assert sorted(path.name for path in archives.iterdir()) == [
        "hello_2.10-5build1_amd64.deb",
        "lock",
        "partial",
    ]


def test_seed_fails_closed_and_places_nothing_when_the_index_cannot_be_read(
    tmp_path, tools, capsys, monkeypatch
):
    tools.publish(index_record(HELLO, fake_deb(*HELLO)))
    cache = tmp_path / "cache"
    write_cache(cache, {"hello_2.10-5build1_amd64.deb": fake_deb(*HELLO)})
    archives = archives_dir(tmp_path)
    tar_path = tmp_path / "seed.tar"
    module.main(["pack", "--cache", str(cache), "--output", str(tar_path)])
    monkeypatch.setenv("FAKE_INDEXTARGETS_FAIL", "1")

    with pytest.raises(Exception):
        module.main(["seed", "--tar", str(tar_path), "--archives", str(archives)])

    assert sorted(path.name for path in archives.iterdir()) == ["lock", "partial"]
    assert not tar_path.exists()


def test_seed_requires_apts_archive_directory(tmp_path, tools):
    tar_path = tmp_path / "seed.tar"
    tarfile.open(tar_path, "w").close()
    with pytest.raises(SystemExit, match="not a directory"):
        module.cmd_seed(tar_path, tmp_path / "missing")


def test_every_apt_call_disables_the_on_disk_caches_and_reads_trusted_packages_indexes(
    tmp_path, tools, capsys
):
    data = fake_deb(*HELLO)
    tools.publish(index_record(HELLO, data))
    cache = tmp_path / "cache"
    write_cache(cache, {"x.deb": data})
    pack_and_seed(tmp_path, cache, archives_dir(tmp_path), capsys)

    (call,) = tools.call_lines("apt-get ")
    assert call == (
        "apt-get -o Dir::Cache::pkgcache= -o Dir::Cache::srcpkgcache= indextargets "
        "--format $(FILENAME) Created-By: Packages Trusted: yes"
    )
    assert tools.call_lines("apt-helper ") == [f"apt-helper cat-file {tools.index}"]
    assert module.APT_GET[1:] == (
        "-o",
        "Dir::Cache::pkgcache=",
        "-o",
        "Dir::Cache::srcpkgcache=",
    )


def _tree(directory: Path) -> dict[str, tuple[int, str]]:
    result = {}
    for path in sorted(directory.rglob("*")):
        info = path.lstat()
        digest = sha256(path.read_bytes()) if stat.S_ISREG(info.st_mode) else ""
        result[str(path.relative_to(directory))] = (info.st_mode, digest)
    return result


def test_check_lists_only_the_archives_that_pass_and_reads_only(
    tmp_path, tools, capsys
):
    hello, vim = fake_deb(*HELLO), fake_deb(*VIM)
    tools.publish(index_record(HELLO, hello), index_record(VIM, vim))
    archives = archives_dir(tmp_path)
    (archives / "hello_2.10-5build1_amd64.deb").write_bytes(hello)
    (archives / "downloaded-under-another-name.deb").write_bytes(vim)
    (archives / "vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb").write_bytes(flipped(vim))
    (archives / "unlisted_1_amd64.deb").write_bytes(fake_deb("unlisted", "1", "amd64"))
    (archives / "partial/hello_2.10-5build1_amd64.deb").write_bytes(hello)
    outside = tmp_path / "outside.deb"
    outside.write_bytes(hello)
    (archives / "linked.deb").symlink_to(outside)
    before = _tree(archives)

    assert module.main(["check", "--archives", str(archives)]) == 0
    captured = capsys.readouterr()
    manifest = json.loads(captured.out)

    assert _tree(archives) == before
    assert manifest == {
        "schema": "chutes.apt-archive-check",
        "version": 1,
        "checked": 4,
        "skipped": {"sha256 not in the signed index": 2},
        "files": [
            {
                "source": "downloaded-under-another-name.deb",
                "name": "vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb",
                "sha256": sha256(vim),
                "size": len(vim),
            },
            {
                "source": "hello_2.10-5build1_amd64.deb",
                "name": "hello_2.10-5build1_amd64.deb",
                "sha256": sha256(hello),
                "size": len(hello),
            },
        ],
    }
    assert "4 archives, 2 pass, 2 skipped" in captured.err


def _checked(tmp_path, tools, capsys, files):
    tools.publish(*(index_record(fields, data) for fields, data in files))
    archives = archives_dir(tmp_path)
    for fields, data in files:
        (archives / module.archive_name(*fields, "deb")).write_bytes(data)
    manifest = tmp_path / "check.json"
    module.main(["check", "--archives", str(archives), "--output", str(manifest)])
    capsys.readouterr()
    return archives, manifest


def test_store_copies_the_checked_bytes_one_at_a_time_by_rename(
    tmp_path, tools, capsys
):
    hello, vim = fake_deb(*HELLO), fake_deb(*VIM)
    archives, manifest = _checked(tmp_path, tools, capsys, [(HELLO, hello), (VIM, vim)])
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb").write_bytes(b"stale")

    module.main(
        [
            "store",
            "--from",
            str(archives),
            "--manifest",
            str(manifest),
            "--cache",
            str(cache),
        ]
    )
    out = capsys.readouterr().out

    assert debs(cache) == {
        "hello_2.10-5build1_amd64.deb": hello,
        "vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb": vim,
    }
    assert "stored 2, already cached 0, refused 0" in out
    assert sorted(path.name for path in cache.iterdir()) == sorted(debs(cache))
    for name in debs(cache):
        assert stat.S_IMODE((cache / name).stat().st_mode) == 0o644

    # A second copy-back finds both already cached and rewrites nothing.
    inodes = {name: (cache / name).stat().st_ino for name in debs(cache)}
    module.main(
        [
            "store",
            "--from",
            str(archives),
            "--manifest",
            str(manifest),
            "--cache",
            str(cache),
        ]
    )
    assert "stored 0, already cached 2, refused 0" in capsys.readouterr().out
    assert {name: (cache / name).stat().st_ino for name in debs(cache)} == inodes


def test_store_skips_a_file_that_fails_the_check_or_changed_after_it(
    tmp_path, tools, capsys
):
    hello, vim, tzdata = fake_deb(*HELLO), fake_deb(*VIM), fake_deb(*TZDATA)
    archives, manifest = _checked(
        tmp_path, tools, capsys, [(HELLO, hello), (VIM, vim), (TZDATA, tzdata)]
    )
    # After the check: one file's bytes change (same size), one becomes a link to the
    # genuine bytes, one disappears. None of them reaches the cache.
    (archives / "hello_2.10-5build1_amd64.deb").write_bytes(flipped(hello))
    vim_path = archives / "vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb"
    elsewhere = tmp_path / "elsewhere.deb"
    elsewhere.write_bytes(vim)
    vim_path.unlink()
    vim_path.symlink_to(elsewhere)
    (archives / "tzdata_2026c-0ubuntu0.26.04.1_all.deb").unlink()
    cache = tmp_path / "cache"
    cache.mkdir()

    module.main(
        [
            "store",
            "--from",
            str(archives),
            "--manifest",
            str(manifest),
            "--cache",
            str(cache),
        ]
    )

    assert "stored 0, already cached 0, refused 3" in capsys.readouterr().out
    assert list(cache.iterdir()) == []

    # A file the check skipped is never in the manifest, so it is never copied.
    (archives / "hello_2.10-5build1_amd64.deb").write_bytes(hello)
    corrupted = archives / "late_1_amd64.deb"
    corrupted.write_bytes(flipped(vim))
    module.main(["check", "--archives", str(archives), "--output", str(manifest)])
    capsys.readouterr()
    sources = {item["source"] for item in json.loads(manifest.read_text())["files"]}
    assert sources == {"hello_2.10-5build1_amd64.deb"}


@pytest.mark.parametrize(
    "entry",
    [
        {"source": "../x.deb"},
        {"source": "a/b.deb"},
        {"name": ".hidden.deb"},
        {"name": "x.txt"},
        {"sha256": "A" * 64},
        {"size": -1},
        {"size": "1"},
        {"extra": 1},
    ],
)
def test_store_refuses_a_malformed_manifest(tmp_path, entry):
    item = {"source": "a.deb", "name": "a_1_amd64.deb", "sha256": "a" * 64, "size": 1}
    item.update(entry)
    manifest = tmp_path / "check.json"
    manifest.write_text(
        json.dumps(
            {"schema": "chutes.apt-archive-check", "version": 1, "files": [item]}
        )
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    with pytest.raises(SystemExit, match="malformed manifest entry"):
        module.cmd_store(tmp_path, str(manifest), cache)
    manifest.write_text(json.dumps({"schema": "other", "version": 1, "files": []}))
    with pytest.raises(SystemExit, match="not a chutes.apt-archive-check v1 manifest"):
        module.cmd_store(tmp_path, str(manifest), cache)


def test_pack_takes_the_top_level_regular_deb_files_only(tmp_path, capsys):
    cache = tmp_path / "cache"
    write_cache(
        cache, {"b.deb": b"bb", "a.deb": b"a", "notes.txt": b"x", ".hidden.deb": b"h"}
    )
    (cache / "sub").mkdir()
    (cache / "sub/inner.deb").write_bytes(b"inner")
    (cache / "dir.deb").mkdir()
    (cache / "link.deb").symlink_to(cache / "a.deb")
    (cache / ".chutes-apt-scratch").mkdir()
    output = tmp_path / "seed.tar"

    assert module.main(["pack", "--cache", str(cache), "--output", str(output)]) == 0

    assert "2 cached archives, 3 bytes" in capsys.readouterr().out
    with tarfile.open(output) as tar:
        members = tar.getmembers()
        assert [member.name for member in members] == ["a.deb", "b.deb"]
        assert all(member.isreg() and member.mode == 0o644 for member in members)
        assert all(member.mtime == 0 for member in members)
        assert tar.extractfile("b.deb").read() == b"bb"
    with pytest.raises(SystemExit, match="absolute path"):
        module.cmd_pack(Path("relative"), output)


@pytest.mark.parametrize(
    "fields, name",
    [
        (HELLO, "hello_2.10-5build1_amd64.deb"),
        (VIM, "vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb"),
        (TZDATA, "tzdata_2026c-0ubuntu0.26.04.1_all.deb"),
        (
            ("libstdc++6", "16-20260322-1ubuntu1", "amd64"),
            "libstdc++6_16-20260322-1ubuntu1_amd64.deb",
        ),
        (("x", "1%2", "amd64"), "x_1%252_amd64.deb"),
    ],
)
def test_archive_names_follow_apts_store_names(fields, name):
    # apt 3.2.0 stores vim-tiny 2:9.1.2141-1ubuntu4.9 as vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb
    # and tzdata (Architecture: all) as tzdata_2026c-0ubuntu0.26.04.1_all.deb.
    assert module.archive_name(*fields, "deb") == name
    assert module.plain_deb_name(name)


@pytest.mark.parametrize(
    "name, plain",
    [
        ("a.deb", True),
        ("a%3a.deb", True),
        ("../a.deb", False),
        ("a/b.deb", False),
        (".a.deb", False),
        ("a.udeb", False),
        ("a b.deb", False),
        ("a\n.deb", False),
        ("", False),
    ],
)
def test_plain_deb_names(name, plain):
    assert module.plain_deb_name(name) is plain


def test_the_tool_has_no_template_syntax():
    # The common role passes the tool to the build guest through an Ansible file lookup.
    text = SCRIPT.read_text()
    assert "{{" not in text and "{%" not in text and "{#" not in text
