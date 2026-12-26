"""A class's packaged kernel (``guest_packaged_kernel`` in vars/cpu-release.yml): run-vm installs the pinned
packages in the base image before its first boot, and the image is left with exactly that kernel.

The install script runs here for real, with stand-ins for apt-get and dpkg-query and a scratch root.
"""

import hashlib
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
RUN_VM = GUEST / "roles/run-vm"
SCRIPT = RUN_VM / "files/install-only-kernel.sh"
RELEASE_VARS = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
KERNEL = RELEASE_VARS["sandbox_kernel"]
OLD = "7.0.0-30"
NEW = KERNEL["release"].removesuffix("-generic")
STEP = "Give the class its packaged kernel offline"


def _packaged(sandbox_node):
    environment = Environment()
    environment.filters["bool"] = bool
    expression = (
        RELEASE_VARS["guest_packaged_kernel"]
        .strip()
        .removeprefix("{{")
        .removesuffix("}}")
    )
    return environment.compile_expression(expression)(
        sandbox_node=sandbox_node, sandbox_kernel=KERNEL
    )


def test_only_the_sandbox_class_has_a_packaged_kernel():
    assert _packaged(True) == KERNEL
    assert _packaged(False) == {}
    marked = set()
    for path in sorted(GUEST.glob("inventory*.yml")):
        variables = yaml.safe_load(path.read_text())["all"].get("vars") or {}
        if variables.get("sandbox_node"):
            marked.add(path.name)
            assert variables["provider"] == "gcp", path.name
    assert marked == {path.name for path in GUEST.glob("inventory.sandbox-*.yml")}


def test_the_packages_are_one_release_pinned_by_digest():
    """The modules, the two module packages linux-modules depends on, the signed image and the headers (the
    common role installs image and headers by version, and finds them in place)."""
    assert KERNEL["release"] == KERNEL["version"].rsplit(".", 1)[0] + "-generic"
    assert re.fullmatch(r"[0-9a-f]{64}", KERNEL["vmlinuz_sha256"])
    assert re.fullmatch(
        r"https://snapshot\.ubuntu\.com/ubuntu/[0-9]{8}T[0-9]{6}Z/pool/main/l",
        KERNEL["package_base_url"],
    )
    names = []
    for package in KERNEL["packages"]:
        assert set(package) == {"path", "sha256"}
        assert re.fullmatch(r"[0-9a-f]{64}", package["sha256"])
        name, version, _ = package["path"].rsplit("/", 1)[1].split("_")
        assert version == KERNEL["version"]
        names.append(name)
    generic = f"{NEW}-generic"
    assert names == [
        f"linux-modules-{generic}",
        f"linux-main-modules-zfs-{generic}",
        f"linux-main-modules-v4l2loopback-{generic}",
        f"linux-image-{generic}",
        f"linux-headers-{NEW}",
        f"linux-headers-{generic}",
    ]


def test_run_vm_installs_it_offline_before_the_image_is_saved_or_booted():
    tasks = yaml.safe_load((RUN_VM / "tasks/main.yml").read_text())
    (prepare,) = [
        t
        for t in tasks
        if t.get("name") == "Prepare base image and save offline checkpoint"
    ]
    names = [t["name"] for t in prepare["block"]]
    step = prepare["block"][names.index(STEP)]
    assert step["when"] == "guest_packaged_kernel | default({}) | length > 0"
    assert names.index("Install kernel and boot packages offline") < names.index(STEP)
    assert names.index(
        "Install kernel and boot packages offline with the build-host package cache"
    ) < names.index(STEP)
    assert names.index(STEP) < names.index("Save prepared offline checkpoint")
    download, install = step["block"][1:]
    assert download["ansible.builtin.get_url"]["checksum"] == "sha256:{{ item.sha256 }}"
    assert download["loop"] == "{{ guest_packaged_kernel.packages }}"
    argv = install["ansible.builtin.command"]["argv"]
    assert (
        argv[0] == "virt-customize"
        and "--no-network" in argv
        and "--network" not in argv
    )
    assert [t["name"] for t in step["always"]] == [
        "Remove the packaged kernel's download directory"
    ]


DPKG_QUERY = """#!/bin/bash
# stand-in: "-W -f FORMAT" lists the packages, "-W -f '${Version}' NAME" prints one version
if [ $# = 4 ]; then grep -P "^$4\\t" "$STATE" | cut -f 2; exit; fi
while IFS=$'\\t' read -r name _; do printf 'ii \\t%s\\n' "$name"; done < "$STATE"
"""
APT_GET = """#!/bin/bash
# "-s autoremove" names what only a metapackage asked for, once that is gone
if [[ " $* " == *" -s "* ]]; then
  grep -qP "^linux-image-generic\\\\t" "$STATE" || echo "Remv thermald [1] (1 stand-in)"
  echo "Remv already-orphaned [1]"
  exit
fi
echo "$*" >> "$LOG"
files() { # NAME: what the package puts on the disk
  case $1 in
    linux-image-[0-9]*) r=${1#linux-image-}; echo "$ROOT/boot/vmlinuz-$r $ROOT/boot/initrd.img-$r" ;;
    linux-modules-[0-9]*) echo "$ROOT/usr/lib/modules/${1#linux-modules-}" ;;
  esac
}
case " $* " in
  *" install "*)
    for path in "$@"; do
      [[ $path == *.deb ]] || continue
      name=$(basename "$path"); printf '%s\\t%s\\n' "${name%%_*}" "$VERSION" >> "$STATE"
      for f in $(files "${name%%_*}"); do case $f in *modules*) mkdir -p "$f" ;; *) printf kernel > "$f" ;; esac; done
    done ;;
  *" purge "*)
    seen=
    for name in "$@"; do
      [ -n "$seen" ] || { [ "$name" = purge ] && seen=1; continue; }
      [ "$name" = "${STUCK:-}" ] && continue
      grep -vP "^$name\\t" "$STATE" > "$STATE.new"; mv "$STATE.new" "$STATE"
      for f in $(files "$name"); do rm -rf "$f"; done
    done ;;
esac
"""
BASE = [
    "linux-base",
    "thermald",
    f"linux-headers-{OLD}",
    f"linux-headers-{OLD}-generic",
    "linux-headers-generic",
    "linux-headers-virtual",
    f"linux-image-{OLD}-generic",
    "linux-image-generic",
    "linux-image-virtual",
    "linux-libc-dev",
    f"linux-main-modules-zfs-{OLD}-generic",
    f"linux-modules-{OLD}-generic",
    f"linux-tools-{OLD}",
    f"linux-tools-{OLD}-generic",
    "linux-tools-common",
    "linux-virtual",
    "podman",
]


def _run(tmp_path, *, digest=None, version=None, stuck="", base=BASE):
    """The script over a scratch root, with its absolute paths moved under it."""
    root = tmp_path / "root"
    tools = tmp_path / "bin"
    debs = tmp_path / "debs"
    for directory in (
        root / "boot",
        root / "usr/lib/modules" / f"{OLD}-generic",
        tools,
        debs,
    ):
        directory.mkdir(parents=True)
    for name in ("vmlinuz", "initrd.img"):
        (root / "boot" / f"{name}-{OLD}-generic").write_text("old")
    for package in KERNEL["packages"]:
        (debs / package["path"].rsplit("/", 1)[1]).write_text("")
    apt_mark = '#!/bin/bash\necho "apt-mark $*" >> "$LOG"\n'
    for name, text in (
        ("dpkg-query", DPKG_QUERY),
        ("apt-get", APT_GET),
        ("apt-mark", apt_mark),
    ):
        (tools / name).write_text(text.replace("\\\\", "\\"))
        (tools / name).chmod(0o755)
    state = tmp_path / "state"
    state.write_text("".join(f"{name}\t{OLD}.30\n" for name in base))
    script = tmp_path / "script.sh"
    script.write_text(
        SCRIPT.read_text()
        .replace("/boot/", f"{root}/boot/")
        .replace("/usr/lib/modules", f"{root}/usr/lib/modules")
    )
    result = subprocess.run(
        [
            "/bin/bash",
            str(script),
            KERNEL["release"],
            version or KERNEL["version"],
            digest or hashlib.sha256(b"kernel").hexdigest(),
            str(debs),
        ],
        env={
            "PATH": f"{tools}:/usr/bin:/bin",
            "ROOT": str(root),
            "STATE": str(state),
            "LOG": str(tmp_path / "log"),
            "VERSION": KERNEL["version"],
            "STUCK": stuck,
        },
        capture_output=True,
        text=True,
    )
    left = [line.split("\t")[0] for line in state.read_text().splitlines()]
    return result, left, (tmp_path / "log").read_text().splitlines(), root


def test_the_script_leaves_the_pinned_kernel_alone(tmp_path):
    result, left, log, root = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    installed = [
        package["path"].rsplit("/", 1)[1].split("_")[0]
        for package in KERNEL["packages"]
    ]
    # The kernel's own tools and metapackages go with it; what no kernel version owns stays.
    assert sorted(left) == sorted(
        [
            "linux-base",
            "thermald",
            "linux-libc-dev",
            "linux-tools-common",
            "podman",
            *installed,
        ]
    )
    assert sorted(p.name for p in (root / "boot").iterdir()) == [
        f"initrd.img-{KERNEL['release']}",
        f"vmlinuz-{KERNEL['release']}",
    ]
    assert [p.name for p in (root / "usr/lib/modules").iterdir()] == [KERNEL["release"]]
    assert len(log) == 3
    # apt takes a local file only by its absolute path.
    debs = [word for word in log[0].split() if word.endswith(".deb")]
    assert len(debs) == len(installed) and all(word.startswith("/") for word in debs)
    # What only the removed metapackages asked for outlives the build's later autoremove; an older orphan does not.
    assert log[2] == "apt-mark manual thermald"


def test_a_base_image_without_another_kernel_purges_nothing(tmp_path):
    result, _, log, _ = _run(tmp_path, base=["linux-base"])
    # The scratch root still holds the old kernel's files, which no package owns: refused.
    assert len(log) == 1 and result.returncode == 1 and "/boot holds" in result.stderr


@pytest.mark.parametrize(
    "case,message",
    [
        ({"digest": "0" * 64}, "is not the pinned file"),
        ({"version": "7.0.0-56.57"}, "is not 7.0.0-56.57"),
        ({"stuck": f"linux-image-{OLD}-generic"}, "/boot holds"),
        ({"stuck": f"linux-modules-{OLD}-generic"}, "/usr/lib/modules holds"),
    ],
)
def test_any_other_result_fails_the_build(tmp_path, case, message):
    result, _, _, _ = _run(tmp_path, **case)
    assert result.returncode == 1 and message in result.stderr, result.stderr
