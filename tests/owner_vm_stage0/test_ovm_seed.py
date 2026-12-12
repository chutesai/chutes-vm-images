"""The owner-OS seed role: it creates the seed's directory itself, before the copy, because it runs
before the stage-0 role that creates stage 0's other directories; and it scrubs Python bytecode from the
seed root before reconstruct-rootfs.py, which refuses any."""

import os
import shutil
import subprocess
import sys

import pytest
import yaml

from .conftest import REPO_ROOT

SEED = REPO_ROOT / "ansible/guest/roles/owner-vm-seed"
ANSIBLE = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")
CREATE = "Create the seed's directory in the stage-0 root"
INSTALL = "Install the seed into the stage-0 root"


def _tasks():
    return yaml.safe_load((SEED / "tasks/main.yml").read_text())


def test_the_seed_directory_is_created_before_the_copy():
    tasks = _tasks()
    names = [task["name"] for task in tasks]
    assert names.index(CREATE) + 1 == names.index(INSTALL)
    create = tasks[names.index(CREATE)]["ansible.builtin.file"]
    assert create == {
        "path": "{{ owner_vm_seed_output | dirname }}",
        "state": "directory",
        "owner": "root",
        "group": "root",
        "mode": "0755",
    }
    defaults = yaml.safe_load((SEED / "defaults/main.yml").read_text())
    assert defaults["owner_vm_seed_output"] == "/usr/share/chutes-owner-vm/seed.ext4"
    # The stage-0 role creates the same directory later with the same mode.
    stage0 = yaml.safe_load(
        (REPO_ROOT / "ansible/guest/roles/owner-vm-stage0/tasks/main.yml").read_text()
    )
    (directories,) = [
        t for t in stage0 if "/usr/share/chutes-owner-vm" in (t.get("loop") or [])
    ]
    assert directories["ansible.builtin.file"]["mode"] == "0755"


@pytest.mark.skipif(ANSIBLE is None, reason="ansible-playbook is not installed")
def test_the_install_succeeds_into_an_absent_directory(tmp_path):
    """The role's two tasks, verbatim but for the owner (a non-root test cannot chown to root), into a
    fresh root where the directory does not exist."""
    tasks = _tasks()
    names = [task["name"] for task in tasks]
    selected = []
    for name in (CREATE, INSTALL):
        task = yaml.safe_load(yaml.safe_dump(tasks[names.index(name)]))
        module = next(key for key in task if key.startswith("ansible.builtin."))
        task[module].pop("owner", None)
        task[module].pop("group", None)
        selected.append(task)
    work = tmp_path / "seed-work"
    (work / "scratch").mkdir(parents=True)
    (work / "scratch/seed.ext4").write_bytes(b"seed")
    output = tmp_path / "root/usr/share/chutes-owner-vm/seed.ext4"
    assert not output.parent.exists()
    playbook = [
        {
            "hosts": "localhost",
            "connection": "local",
            "gather_facts": False,
            "tasks": selected,
        }
    ]
    (tmp_path / "play.yml").write_text(yaml.safe_dump(playbook, sort_keys=False))
    result = subprocess.run(
        [
            ANSIBLE,
            "-i",
            "localhost,",
            str(tmp_path / "play.yml"),
            "-e",
            f"owner_vm_seed_work={work}",
            "-e",
            f"owner_vm_seed_output={output}",
        ],
        env={
            "HOME": str(tmp_path),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "ANSIBLE_LOCAL_TEMP": str(tmp_path / "t"),
            "ANSIBLE_NOCOLOR": "1",
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout[-3000:]
    assert output.read_bytes() == b"seed"
    assert oct(output.parent.stat().st_mode & 0o777) == "0o755"
    assert oct(output.stat().st_mode & 0o777) == "0o644"


# --- Python bytecode (reconstruct-rootfs.py refuses it with rc 3, e.g. under _yaml/__pycache__) -------

SCRUB = SEED / "files/owner-vm-seed-scrub.sh"
RECONSTRUCT = REPO_ROOT / "guest-tools/scripts/reconstruct-rootfs.py"
# The role's --exclude-contents.
EXCLUDES = ("dev", "proc", "sys", "run", "tmp")
# Where the seed's maintainer scripts byte-compile (py3compile -p, python3.X -E -S py_compile.py).
BYTECODE = (
    "usr/lib/python3/dist-packages/_yaml/__pycache__/__init__.cpython-314.pyc",
    "usr/lib/python3/dist-packages/yaml/__pycache__/loader.cpython-314.pyc",
    "usr/lib/python3/dist-packages/netplan/__pycache__/cli.cpython-314.pyc",
    "usr/lib/python3.14/__pycache__/os.cpython-314.pyc",
    "usr/lib/python3.14/encodings/__pycache__/utf_8.cpython-314.opt-1.pyc",
    "usr/share/python3/debpython/__pycache__/files.cpython-314.pyc",
    "usr/share/zz-stray/stray.pyc",
    "usr/share/zz-stray/stray.pyo",
)


def _reconstruct():
    import importlib.util

    spec = importlib.util.spec_from_file_location("ovm_seed_reconstruct", RECONSTRUCT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_root(tmp_path):
    root = tmp_path / "root"
    for relative, content in (
        ("etc/os-release", "ID=ubuntu\n"),
        ("usr/lib/python3/dist-packages/_yaml/__init__.py", "x = 1\n"),
        ("usr/lib/python3/dist-packages/yaml/loader.py", "y = 1\n"),
        ("usr/lib/python3.14/os.py", "z = 1\n"),
        ("usr/bin/python3.14", "#!/bin/false\n"),
    ):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(content)
    for relative in BYTECODE:
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(b"\x0d\x0d\x0d\x0a bytecode")
    return root


def _scrub(root):
    return subprocess.run(
        ["bash", str(SCRUB), str(root)], capture_output=True, text=True
    )


def test_reconstruction_refuses_a_seed_root_with_bytecode(tmp_path):
    """reconstruct-rootfs.py (with the role's arguments) refuses the unscrubbed seed root with rc 3
    at the first bytecode path, and each kind of bytecode on its own."""
    root = _seed_root(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            str(RECONSTRUCT),
            "--source",
            str(root),
            "--manifest",
            str(tmp_path / "out/manifest.json"),
            "--epoch",
            "1700000000",
            *[arg for name in EXCLUDES for arg in ("--exclude-contents", name)],
            "--refuse-package-archives",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 3
    assert result.stderr.strip() == (
        "non-deterministic release input: /usr/lib/python3/dist-packages/_yaml/__pycache__"
    )
    reconstruct = _reconstruct()
    for relative in ("usr/lib/x/a.pyc", "usr/lib/x/a.pyo", "usr/lib/x/__pycache__"):
        lone = tmp_path / f"lone-{relative.replace('/', '-')}"
        (lone / "usr/lib/x").mkdir(parents=True)
        if relative.endswith("__pycache__"):
            (lone / relative).mkdir()
        else:
            (lone / relative).write_bytes(b"x")
        with pytest.raises(reconstruct.NonDeterministicTree, match=f"/{relative}$"):
            reconstruct.entries(lone, EXCLUDES, refuse_package_archives=True)


def test_the_seed_root_is_scrubbed_of_bytecode_before_reconstruction(tmp_path):
    root = _seed_root(tmp_path)
    result = _scrub(root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "seed scrubbed: no Python bytecode"
    for relative in BYTECODE:
        assert not (root / relative).exists(), relative
        assert (
            not (root / relative).parent.name == "__pycache__"
            or not (root / relative).parent.exists()
        )
    # Sources and every other file stay.
    assert (root / "usr/lib/python3/dist-packages/_yaml/__init__.py").read_text() == (
        "x = 1\n"
    )
    assert (root / "usr/lib/python3.14/os.py").exists()
    assert (root / "etc/os-release").exists()
    # The scrubbed root passes the same refusal rules.
    reconstruct = _reconstruct()
    names = [
        relative
        for relative, _path, _info in reconstruct.entries(
            root, EXCLUDES, refuse_package_archives=True
        )
    ]
    assert "usr/lib/python3/dist-packages/_yaml/__init__.py" in names
    assert not any(
        "__pycache__" in name or name.endswith((".pyc", ".pyo")) for name in names
    )


def test_the_scrub_fails_on_bytecode_it_cannot_remove_or_a_non_seed_root(tmp_path):
    root = _seed_root(tmp_path)
    # A link named like bytecode is not a regular file the seal's scrub deletes: refused loudly here
    # rather than by reconstruct-rootfs.py later.
    os.symlink("/dev/null", root / "usr/lib/python3/dist-packages/linked.pyc")
    result = _scrub(root)
    assert result.returncode == 1
    assert (
        "bytecode left after the scrub: /usr/lib/python3/dist-packages/linked.pyc"
        in (result.stderr)
    )
    result = _scrub(tmp_path / "nothing")
    assert result.returncode == 1 and "not a seed root" in result.stderr


def test_the_scrub_is_the_last_edit_before_the_seed_is_sized_and_reconstructed():
    tasks = _tasks()
    names = [task["name"] for task in tasks]
    scrub = names.index(
        "Remove Python bytecode from the seed root (the guest seal's scrub)"
    )
    bootstrap = names.index(
        "Bootstrap the seed root from the pinned snapshot (mmdebstrap minbase)"
    )
    finish = names.index(
        "Finish the seed tree offline"
    )
    shadow = names.index(
        "Normalize the seed's password-change dates (reproducible /etc/shadow)"
    )
    size = names.index("Size the seed image (content plus headroom, 64 MiB aligned)")
    reconstruct = names.index(
        "Reconstruct the seed as a deterministic ext4 (twice built and compared)"
    )
    assert bootstrap < finish < shadow < scrub < size < reconstruct
    assert size == scrub + 1
    assert tasks[scrub]["ansible.builtin.command"]["argv"] == [
        "{{ owner_vm_seed_work }}/scrub.sh",
        "{{ owner_vm_seed_work }}/root",
    ]
    staged = tasks[names.index("Stage the seed tools")]["loop"]
    assert {"src": "owner-vm-seed-scrub.sh", "dest": "scrub.sh"} in staged
    assert os.access(SCRUB, os.X_OK)
    # No incidental bytecode from an interpreter the build runs over the seed root.
    for index in (bootstrap, finish, shadow, reconstruct):
        assert tasks[index]["environment"]["PYTHONDONTWRITEBYTECODE"] == "1"
    # The scrub is the guest seal's (roles/dm-verity), verbatim.
    seal = (REPO_ROOT / "ansible/guest/roles/dm-verity/tasks/main.yml").read_text()
    text = SCRUB.read_text()
    for line in (
        'find "$root" -xdev -type d -name __pycache__ -prune -exec rm -rf -- {} +',
        "find \"$root\" -xdev -type f \\( -name '*.pyc' -o -name '*.pyo' \\) -delete",
    ):
        assert line in seal and line in text, line


FINISH = SEED / "files/owner-vm-seed-finish.sh"


def _bootstrapped_root(tmp_path):
    """A seed root as mmdebstrap leaves it: the files the finish script checks, the maintainer scripts'
    bytecode, apt-get clean's archives/lock and partial/, an empty machine-id, empty login records and
    a host key."""
    root = _seed_root(tmp_path)
    executable = (
        "usr/lib/systemd/systemd",
        "usr/sbin/sshd",
        "usr/bin/dockerd",
        "usr/sbin/dmsetup",
    )
    for relative in (
        *executable,
        "usr/lib/systemd/system/systemd-networkd.service",
        "usr/lib/systemd/system/systemd-networkd.socket",
        "usr/lib/systemd/system/systemd-networkd-wait-online.service",
        "usr/lib/systemd/system/systemd-resolved.service",
        "usr/lib/systemd/system/systemd-timesyncd.service",
        "usr/lib/systemd/system/systemd-logind.service",
        "usr/lib/systemd/system/dbus.socket",
        "usr/lib/udev/rules.d/70-power-switch.rules",
        # Dmsetup's device-mapper rules (Ubuntu's names).
        "usr/lib/udev/rules.d/55-dm.rules",
        "usr/lib/udev/rules.d/60-persistent-storage-dm.rules",
        "etc/ssh/ssh_host_ed25519_key",
        "var/cache/debconf/config.dat-old",
    ):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("x\n")
    for relative in executable:
        os.chmod(root / relative, 0o755)
    (root / "etc/passwd").write_text("root:x:0:0:root:/root:/bin/sh\n")
    (root / "etc/shadow").write_text("root:!:20000:0:99999:7:::\n")
    (root / "etc/machine-id").write_text("")
    for relative in (
        "var/cache/apt/archives/partial",
        "var/lib/apt/lists/partial",
        "var/log/journal",
        "etc/apt/sources.list.d",
        "etc/netplan",
    ):
        (root / relative).mkdir(parents=True)
    (root / "var/cache/apt/archives/lock").write_text("")
    (root / "var/lib/apt/lists/lock").write_text("")
    # apt's caches (the seal refuses srcpkgcache.bin under --refuse-package-archives).
    (root / "var/cache/apt/pkgcache.bin").write_bytes(b"cache")
    (root / "var/cache/apt/srcpkgcache.bin").write_bytes(b"source cache")
    for name in ("wtmp", "btmp", "lastlog"):
        (root / "var/log" / name).write_text("")
    return root


def test_a_bootstrapped_seed_passes_the_refusal_rules_after_finish_and_scrub(tmp_path):
    """An unscrubbed seed root is refused at its first bytecode path, and apt's archives/lock (kept by
    mmdebstrap's apt-get clean) by --refuse-package-archives. After the finish script and the scrub, a root as mmdebstrap leaves it passes every rule of the role's reconstruction.
    """
    root = _bootstrapped_root(tmp_path)
    reconstruct = _reconstruct()
    with pytest.raises(reconstruct.NonDeterministicTree):
        reconstruct.entries(root, EXCLUDES, refuse_package_archives=True)
    finished = subprocess.run(
        [
            "bash",
            str(FINISH),
            str(root),
            "http://archive.ubuntu.com/ubuntu",
            "http://security.ubuntu.com/ubuntu",
            "resolute",
        ],
        capture_output=True,
        text=True,
    )
    assert finished.returncode == 0, finished.stderr
    assert sorted(os.listdir(root / "var/cache/apt/archives")) == []
    assert not (root / "var/cache/apt/srcpkgcache.bin").exists()
    assert not (root / "var/cache/apt/pkgcache.bin").exists()
    with pytest.raises(reconstruct.NonDeterministicTree, match="__pycache__"):
        reconstruct.entries(root, EXCLUDES, refuse_package_archives=True)
    assert _scrub(root).returncode == 0
    names = [
        relative
        for relative, _path, _info in reconstruct.entries(
            root, EXCLUDES, refuse_package_archives=True
        )
    ]
    assert "var/cache/apt/archives" in names
    assert not any(name.startswith("var/cache/apt/archives/") for name in names)
    assert "etc/ssh/ssh_host_ed25519_key" not in names


def test_reconstruction_refuses_apts_source_cache_the_finish_removes(tmp_path):
    """--refuse-package-archives, which the seed's
    reconstruction passes, refuses var/cache/apt/srcpkgcache.bin; mmdebstrap's apt-get clean and the finish
    script's *.bin removal leave none."""
    root = _seed_root(tmp_path)
    assert _scrub(root).returncode == 0
    (root / "var/cache/apt").mkdir(parents=True)
    (root / "var/cache/apt/srcpkgcache.bin").write_bytes(b"source cache")
    reconstruct = _reconstruct()
    with pytest.raises(
        reconstruct.NonDeterministicTree, match="/var/cache/apt/srcpkgcache.bin$"
    ):
        reconstruct.entries(root, EXCLUDES, refuse_package_archives=True)
    assert '"$root"/var/cache/apt/*.bin' in FINISH.read_text()


def _finish(root):
    return subprocess.run(
        [
            "bash",
            str(FINISH),
            str(root),
            "http://archive.ubuntu.com/ubuntu",
            "http://security.ubuntu.com/ubuntu",
            "resolute",
        ],
        capture_output=True,
        text=True,
    )


def test_the_seed_carries_dmsetup_and_its_device_mapper_udev_rules(tmp_path):
    """Without the device-mapper udev rules /dev/mapper/owner-root (the fstab's root) vanishes at
    the first change uevent on its dm node, as no rule names it again. The seed installs
    dmsetup; the finish script refuses a seed root without dmsetup or its rules (Ubuntu 26.04's dmsetup
    ships them as 55-dm.rules, which holds the mapper/<name> link, and 60-persistent-storage-dm.rules;
    upstream calls them 10-dm.rules and 13-dm-disk.rules)."""
    defaults = yaml.safe_load((SEED / "defaults/main.yml").read_text())
    assert "dmsetup" in defaults["owner_vm_seed_packages"]
    assert _finish(_bootstrapped_root(tmp_path / "ok")).returncode == 0
    for missing in (
        "usr/sbin/dmsetup",
        "usr/lib/udev/rules.d/55-dm.rules",
        "usr/lib/udev/rules.d/60-persistent-storage-dm.rules",
    ):
        root = _bootstrapped_root(tmp_path / missing.replace("/", "_"))
        (root / missing).unlink()
        finished = _finish(root)
        assert finished.returncode != 0, missing
        assert f"seed: missing {missing} (device-mapper udev rules)" in finished.stderr
