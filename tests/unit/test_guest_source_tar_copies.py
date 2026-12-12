"""The guest source sets travel as one controller-built tar each.

Each set (the guest-services staging set, the chutes-agent, chutes-provision and storage-node
sources) is packed on the controller with ``tar --owner=0 --group=0 --numeric-owner`` and unpacked
in the guest with no owner, group, mode or tar options, so GNU tar, running as root, applies the
archive's owners and modes; every directory ends 0755 whatever the checkout's umask.
"""

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

UNIT_DIR = Path(__file__).resolve().parent
if str(UNIT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIT_DIR))
import build_gate_testkit  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
PLAYBOOKS = GUEST / "playbooks"
ROLES = GUEST / "roles"
FLAGS = ["tar", "--owner=0", "--group=0", "--numeric-owner"]
# The build VM's umask for the root module processes: directories created in the guest get
# 0o777 & ~umask (0755).
GUEST_UMASK = 0o022

SETS = {
    "guest-services": {
        "file": ROLES / "guest-services/tasks/install-guest-services.yml",
        "tempfile": "Create a controller directory for the guest source archive",
        "pack": "Pack the root build artifacts and guest source packages on the controller",
        "unpack": "Copy root build artifacts and guest source packages to temp directory",
        "cleanup": "Remove the controller's guest source archive",
        "register": "guest_source_archive_dir",
        "archive": "guest-source.tar",
        "dest": "{{ build_dir.path }}",
        # The guest virtualenv's lock (src/pyproject.toml, src/poetry.lock) and each package's Python
        # package directory only: no root development lock, no package README.md, VERSION or
        # pyproject.toml.
        "members": [
            ("{{ playbook_dir }}/../../../src", ["pyproject.toml", "poetry.lock"]),
            (
                "{{ playbook_dir }}/../../..",
                [
                    "src/chutes-guest-services/chutes_guest_services",
                    "src/chutes-guest-common/chutes_guest_common",
                ],
            ),
            (
                "{{ playbook_dir }}/../../../guest-tools/scripts",
                ["poetry-lock-requirements.py"],
            ),
        ],
    },
    "chutes-agent": {
        "file": ROLES / "chutes-agent/tasks/main.yml",
        "tempfile": "Create a controller directory for the chutes-agent source archive",
        "stage": "Stage the chutes-agent source on the controller (file modes kept)",
        "dirmode": "Set every staged chutes-agent directory to 0755 (the copy's directory mode)",
        "pack": "Pack the chutes-agent source on the controller",
        "unpack": "Copy chutes-agent source",
        "cleanup": "Remove the controller's chutes-agent source archive",
        "register": "chutes_agent_source_archive_dir",
        "archive": "chutes-agent-source.tar",
        "dest": "/opt/chutes-agent/",
        "members": [("{{ playbook_dir }}/../../../src/chutes-agent", ["chutes_agent"])],
    },
    "chutes-provision": {
        "file": ROLES / "chutes-provision/tasks/main.yml",
        "tempfile": "Create a controller directory for the chutes-provision source archive",
        "stage": "Stage the chutes-provision source on the controller (file modes kept)",
        "dirmode": (
            "Set every staged chutes-provision directory to 0755 (the copy's directory mode)"
        ),
        "pack": "Pack the chutes-provision source on the controller",
        "unpack": "Copy chutes-provision source",
        "cleanup": "Remove the controller's chutes-provision source archive",
        "register": "chutes_provision_source_archive_dir",
        "archive": "chutes-provision-source.tar",
        "dest": "/opt/chutes-provision/",
        "members": [
            ("{{ playbook_dir }}/../../../src/chutes-provision", ["chutes_provision"])
        ],
    },
    "chutes-storage-node": {
        "file": ROLES / "storage-node/tasks/main.yml",
        "tempfile": "Create a controller directory for the storage-node source archive",
        "stage": "Stage the storage-node source on the controller (file modes kept)",
        "dirmode": "Set every staged storage-node directory to 0755 (the copy's directory mode)",
        "pack": "Pack the storage-node source on the controller",
        "unpack": "Copy the storage-node source",
        "cleanup": "Remove the controller's storage-node source archive",
        "register": "chutes_storage_node_source_archive_dir",
        "archive": "chutes-storage-node-source.tar",
        "dest": "/opt/chutes-storage-node/",
        "members": [
            ("{{ playbook_dir }}/../../../src/chutes-storage-node", ["chutes_storage_node"])
        ],
    },
}
NAMES = sorted(SETS)
# The directories the guest-services archive does not carry, which its extraction creates (the build
# directory's src is the role's own task).
GUEST_SERVICES_PARENTS = {"src", "src/chutes-guest-services", "src/chutes-guest-common"}
# The sets packed from a controller copy whose directories are 0755, the guest's default mode,
# whatever the checkout's. The guest-services set's staging modes never reach the image (its final
# recursive task).
STAGED = sorted(name for name in SETS if "stage" in SETS[name])
DIRECTORY_MODE = 0o777 & ~GUEST_UMASK


def _tasks(name):
    return yaml.safe_load(SETS[name]["file"].read_text())


def _task(name, key):
    title = SETS[name][key]
    found = [task for task in _tasks(name) if task.get("name") == title]
    assert len(found) == 1, f"{SETS[name]['file']}: {title!r} found {len(found)} times"
    return found[0]


def _expected_argv(name):
    spec = SETS[name]
    argv = FLAGS + ["-cf", "{{ " + spec["register"] + ".path }}/" + spec["archive"]]
    for directory, members in spec["members"]:
        # A staged set is packed from its controller copy in the archive directory.
        source = "{{ " + spec["register"] + ".path }}" if name in STAGED else directory
        argv += ["-C", source, *members]
    return argv


def _pack(name, archive_dir, playbook_dir=PLAYBOOKS):
    """Run the set's controller tasks' argv (the stage and directory-mode tasks of a staged set, then the
    pack task) as the controller would, rendered; return the archive path."""
    register = "{{ " + SETS[name]["register"] + ".path }}"
    keys = (["stage", "dirmode"] if name in STAGED else []) + ["pack"]
    for key in keys:
        argv = [
            item.replace("{{ playbook_dir }}", str(playbook_dir)).replace(
                register, str(archive_dir)
            )
            for item in _task(name, key)["ansible.builtin.command"]["argv"]
        ]
        subprocess.run(argv, check=True, capture_output=True, text=True)
    return archive_dir / SETS[name]["archive"]


def _copied_tree(name, source_root):
    """{relative path: source path} of every file and directory a set carries."""
    tree = {}
    for directory, members in SETS[name]["members"]:
        base = Path(directory.replace("{{ playbook_dir }}", str(source_root)))
        for member in members:
            path = base / member
            tree[member] = path
            if path.is_dir():
                for current, dirs, files in os.walk(path):
                    for entry in dirs + files:
                        full = Path(current) / entry
                        tree[str(full.relative_to(base))] = full
    return tree


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _require_gnu_tar():
    build_gate_testkit.require_tools("tar")
    version = subprocess.run(
        ["tar", "--version"], capture_output=True, text=True
    ).stdout
    if "GNU tar" not in version:
        build_gate_testkit.unavailable("GNU tar unavailable")


@pytest.mark.parametrize("name", NAMES)
def test_each_set_is_packed_with_the_specified_tar_flags(name):
    task = _task(name, "pack")
    assert set(task) == {
        "name",
        "delegate_to",
        "become",
        "ansible.builtin.command",
        "changed_when",
    }
    assert task["ansible.builtin.command"] == {"argv": _expected_argv(name)}


@pytest.mark.parametrize("name", STAGED)
def test_a_staged_set_is_copied_with_its_file_modes_and_every_directory_set_to_0755(
    name,
):
    """The agent's, provision's and storage node's directories are 0755 in the guest whatever the
    checkout's modes, so the archive is packed from a controller copy that keeps every name, the
    file modes and timestamps, and has every directory set to 0755.
    """
    spec = SETS[name]
    register = "{{ " + spec["register"] + ".path }}"
    ((directory, (member,)),) = spec["members"]
    for key in ("stage", "dirmode"):
        task = _task(name, key)
        assert set(task) == {
            "name",
            "delegate_to",
            "become",
            "ansible.builtin.command",
            "changed_when",
        }, key
    assert _task(name, "stage")["ansible.builtin.command"] == {
        "argv": [
            "cp",
            "-R",
            "--preserve=mode,timestamps",
            "--",
            f"{directory}/{member}",
            f"{register}/",
        ]
    }
    assert _task(name, "dirmode")["ansible.builtin.command"] == {
        "argv": [
            "find",
            f"{register}/{member}",
            "-type",
            "d",
            "-exec",
            "chmod",
            "0755",
            "{}",
            "+",
        ]
    }
    # The archive is packed from that copy: the same member, below the archive directory.
    assert _expected_argv(name)[-3:] == ["-C", register, member]
    assert "guest-services" not in STAGED and STAGED == [
        "chutes-agent",
        "chutes-provision",
        "chutes-storage-node",
    ]


@pytest.mark.parametrize("name", NAMES)
def test_the_controller_tasks_run_unprivileged_on_the_controller(name):
    register = SETS[name]["register"]
    staged = ["stage", "dirmode"] if name in STAGED else []
    for key in ["tempfile", *staged, "pack", "cleanup"]:
        task = _task(name, key)
        assert task["delegate_to"] == "localhost" and task["become"] is False, key
    tempfile = _task(name, "tempfile")
    assert tempfile["ansible.builtin.tempfile"]["state"] == "directory"
    assert tempfile["register"] == register
    assert _task(name, "cleanup")["ansible.builtin.file"] == {
        "path": "{{ " + register + ".path }}",
        "state": "absent",
    }


@pytest.mark.parametrize("name", NAMES)
def test_the_guest_unpacks_with_the_archives_own_owners_and_modes(name):
    """No owner/group/mode/extra_opts: GNU tar as root keeps the archive's 0:0 and modes."""
    task = _task(name, "unpack")
    assert set(task) == {"name", "ansible.builtin.unarchive"}
    assert task["ansible.builtin.unarchive"] == {
        "src": "{{ " + SETS[name]["register"] + ".path }}/" + SETS[name]["archive"],
        "dest": SETS[name]["dest"],
    }


@pytest.mark.parametrize("name", NAMES)
def test_the_set_is_created_packed_unpacked_and_removed_in_order(name):
    titles = [task.get("name") for task in _tasks(name)]
    staged = ["stage", "dirmode"] if name in STAGED else []
    keys = ["tempfile", *staged, "pack", "unpack", "cleanup"]
    order = [titles.index(SETS[name][key]) for key in keys]
    between = titles[order[0] + 1 : order[-1]]
    extra = ["Create src directory in build dir"] if name == "guest-services" else []
    assert sorted(between) == sorted([SETS[name][key] for key in keys[1:-1]] + extra)
    assert order == sorted(order)
    if name in STAGED:  # the copy and its directory modes, then the archive
        assert order[1:4] == list(range(order[0] + 1, order[0] + 4))
    if name == "guest-services":
        assert titles.index("Create src directory in build dir") < order[2]


@pytest.mark.parametrize("name", NAMES)
def test_no_source_set_is_copied_file_by_file(name):
    for task in _tasks(name):
        copy = task.get("ansible.builtin.copy", {})
        assert "{{ playbook_dir }}" not in str(copy.get("src", "")), task.get("name")


def test_guest_services_final_modes_come_from_the_recursive_task():
    tasks = _tasks("guest-services")
    titles = [task.get("name") for task in tasks]
    assert tasks[-1] == {
        "name": "Set ownership and permissions for entire application directory",
        "ansible.builtin.file": {
            "path": "/opt/chutes-guest",
            "state": "directory",
            "owner": "root",
            "group": "chutes-guest",
            "mode": "0755",
            "recurse": True,
        },
    }
    staging = tasks[titles.index("Copy Python package files")]
    assert staging["ansible.builtin.copy"] == {
        "src": "{{ build_dir.path }}/{{ item }}",
        "dest": "/opt/chutes-guest/{{ item }}",
        "remote_src": True,
        "owner": "root",
        "group": "root",
        "mode": "preserve",
    }
    assert staging["loop"] == [
        "src/chutes-guest-services/",
        "src/chutes-guest-common/",
        "pyproject.toml",
        "poetry.lock",
    ]
    assert titles.index(SETS["guest-services"]["unpack"]) < titles.index(
        "Copy Python package files"
    )


@pytest.mark.parametrize("name", NAMES)
def test_a_source_set_holds_only_regular_files_and_directories(name):
    """tar keeps symlinks and hard links; with neither, the archive holds the plain tree."""
    for relative, path in _copied_tree(name, PLAYBOOKS).items():
        info = os.lstat(path)
        assert stat.S_ISDIR(info.st_mode) or (
            stat.S_ISREG(info.st_mode) and info.st_nlink == 1
        ), relative


@pytest.mark.parametrize("name", NAMES)
def test_the_archive_holds_the_copied_tree_owned_0_0_with_the_controller_modes(
    name, tmp_path
):
    _require_gnu_tar()
    archive = _pack(name, tmp_path)
    expected = _copied_tree(name, PLAYBOOKS)
    with tarfile.open(archive) as handle:
        members = {member.name: member for member in handle.getmembers()}
        assert set(members) == set(expected)
        for relative, member in members.items():
            source = os.stat(expected[relative])
            assert (member.uid, member.gid, member.uname, member.gname) == (
                0,
                0,
                "",
                "",
            ), relative
            if stat.S_ISDIR(source.st_mode) and name in STAGED:
                # 0755, whatever the checkout's directory mode
                assert member.mode == DIRECTORY_MODE, relative
            else:
                assert member.mode == stat.S_IMODE(source.st_mode), relative
            if stat.S_ISDIR(source.st_mode):
                assert member.isdir(), relative
            else:
                assert member.isreg(), relative
                data = handle.extractfile(member).read()
                assert hashlib.sha256(data).hexdigest() == _sha256(
                    expected[relative]
                ), relative


def _umask_022_checkout(name, fake_root):
    """Copy a set into a fake checkout as umask 022 makes it (files 0644 or 0755, directories
    0755), owned by nobody (65534), so the archive's 0:0 can only come from the tar flags.
    """
    playbook_dir = fake_root / "ansible/guest/playbooks"
    playbook_dir.mkdir(parents=True)
    for directory, members in SETS[name]["members"]:
        real = Path(directory.replace("{{ playbook_dir }}", str(PLAYBOOKS))).resolve()
        fake = Path(
            directory.replace("{{ playbook_dir }}", str(playbook_dir))
        ).resolve()
        fake.mkdir(parents=True, exist_ok=True)
        for member in members:
            if (real / member).is_dir():
                shutil.copytree(real / member, fake / member)
                paths = [fake / member] + sorted((fake / member).rglob("*"))
            else:
                (fake / member).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(real / member, fake / member)
                paths = [fake / member]
            for path in paths:
                executable = (
                    path.is_file()
                    and os.stat(real / path.relative_to(fake)).st_mode & 0o111
                )
                os.chmod(path, 0o755 if path.is_dir() or executable else 0o644)
                os.chown(path, 65534, 65534)
    return playbook_dir


@pytest.mark.parametrize("name", NAMES)
def test_unpacking_as_root_gives_the_copys_paths_modes_and_owners(name, tmp_path):
    """The final modes: the unarchive module's extraction (root) of a umask-022 checkout's archive."""
    build_gate_testkit.require_root()
    _require_gnu_tar()
    fake_root = tmp_path / "controller"
    playbook_dir = _umask_022_checkout(name, fake_root)
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    archive = _pack(name, archive_dir, playbook_dir)
    dest = tmp_path / "guest"
    dest.mkdir(mode=0o700 if name == "guest-services" else 0o755)
    os.chmod(dest, 0o700 if name == "guest-services" else 0o755)
    if (
        name == "guest-services"
    ):  # the tempfile build dir (0700) and its src directory (file module, umask)
        (dest / "src").mkdir()
        os.chmod(dest / "src", 0o777 & ~GUEST_UMASK)
    before = os.stat(dest)
    # The unarchive module's extraction command (its --list/--diff runs change nothing).
    subprocess.run(
        ["tar", "--extract", "-C", str(dest), "-f", str(archive)], check=True
    )
    after = os.stat(dest)
    assert (after.st_mode, after.st_uid, after.st_gid) == (
        before.st_mode,
        before.st_uid,
        before.st_gid,
    )
    expected = _copied_tree(name, playbook_dir)
    found = {
        str(Path(current, entry).relative_to(dest))
        for current, dirs, files in os.walk(dest)
        for entry in dirs + files
    }
    assert found - (GUEST_SERVICES_PARENTS if name == "guest-services" else set()) == set(
        expected
    )
    for relative, source in expected.items():
        info = os.lstat(dest / relative)
        assert (info.st_uid, info.st_gid) == (0, 0), relative
        if stat.S_ISDIR(info.st_mode):
            mode = 0o777 & ~GUEST_UMASK  # the guest's default directory mode
        else:
            assert stat.S_ISREG(info.st_mode) and _sha256(dest / relative) == _sha256(
                source
            )
            mode = stat.S_IMODE(os.stat(source).st_mode)  # mode: preserve
        if name != "guest-services":  # guest-services staging modes are reset by the final recursive task
            assert stat.S_IMODE(info.st_mode) == mode, relative


def _checkout_under_umask(name, fake_root, umask):
    """Copy a staged set into a fake checkout as ``umask`` makes it (directories 0o777 & ~umask, files
    0o666 & ~umask, or 0o777 & ~umask where the real file is executable), owned by nobody (65534).
    """
    playbook_dir = fake_root / "ansible/guest/playbooks"
    playbook_dir.mkdir(parents=True)
    ((directory, (member,)),) = SETS[name]["members"]
    real = Path(directory.replace("{{ playbook_dir }}", str(PLAYBOOKS))).resolve()
    fake = Path(directory.replace("{{ playbook_dir }}", str(playbook_dir))).resolve()
    fake.mkdir(parents=True)
    shutil.copytree(real / member, fake / member)
    for path in [fake / member] + sorted((fake / member).rglob("*")):
        executable = (
            path.is_file() and os.stat(real / path.relative_to(fake)).st_mode & 0o111
        )
        base = 0o777 if path.is_dir() or executable else 0o666
        os.chmod(path, base & ~umask)
        os.chown(path, 65534, 65534)
    return playbook_dir


@pytest.mark.parametrize("umask", [0o002, 0o077, 0o022])
@pytest.mark.parametrize("name", STAGED)
def test_a_checkout_under_any_umask_gives_0755_directories_and_its_file_modes(
    name, umask, tmp_path
):
    """From a checkout made under umask 002 (directories 0775, files 0664) or 077 (0700, 0600), the
    extracted tree has 0755 directories, the checkout's file modes (mode: preserve), owner and group
    0 and the same contents, as from a umask-022 checkout.
    """
    build_gate_testkit.require_root()
    _require_gnu_tar()
    fake_root = tmp_path / "controller"
    playbook_dir = _checkout_under_umask(name, fake_root, umask)
    expected = _copied_tree(name, playbook_dir)
    if umask != 0o022:  # the checkout's directories really are not 0755
        assert {
            stat.S_IMODE(os.stat(p).st_mode) for p in expected.values() if p.is_dir()
        } == {0o777 & ~umask}
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    archive = _pack(name, archive_dir, playbook_dir)
    with tarfile.open(archive) as handle:
        members = {member.name: member for member in handle.getmembers()}
    assert set(members) == set(expected)
    dest = tmp_path / "guest"
    dest.mkdir(mode=0o755)
    os.chmod(dest, 0o755)
    subprocess.run(
        ["tar", "--extract", "-C", str(dest), "-f", str(archive)], check=True
    )
    for relative, source in expected.items():
        info = os.lstat(dest / relative)
        assert (info.st_uid, info.st_gid) == (0, 0), relative
        assert (members[relative].uid, members[relative].gid) == (0, 0), relative
        if stat.S_ISDIR(info.st_mode):
            assert stat.S_IMODE(info.st_mode) == DIRECTORY_MODE == 0o755, relative
            assert members[relative].mode == DIRECTORY_MODE, relative
        else:
            assert stat.S_ISREG(info.st_mode), relative
            assert _sha256(dest / relative) == _sha256(source), relative
            mode = stat.S_IMODE(os.stat(source).st_mode)  # mode: preserve
            assert (
                stat.S_IMODE(info.st_mode) == mode == members[relative].mode
            ), relative
            assert mode & ~umask == mode, relative  # the checkout's own file mode
    # The checkout itself is untouched (the directories are set on the controller's copy only).
    for relative, source in expected.items():
        if source.is_dir():
            assert stat.S_IMODE(os.stat(source).st_mode) == 0o777 & ~umask, relative
