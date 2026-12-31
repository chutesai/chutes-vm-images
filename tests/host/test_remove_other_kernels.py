"""guest-tools/scripts/remove-other-kernels.sh over a file tree with stand-ins for the image's dpkg-query and
apt-get, and the dm-verity task that runs it.
"""

import os
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "guest-tools/scripts/remove-other-kernels.sh"
DM_VERITY = ROOT / "ansible/guest/roles/dm-verity/tasks/main.yml"
KEPT, OTHER = "7.0.0-56-generic", "7.0.0-30-generic"

# chroot ROOT /usr/bin/env -u TMPDIR ... NAME=VALUE ... COMMAND: the image's two tools over ROOT/packages (one
# "status name" per line). "apt-get remove" drops the packages, what depends on them (the metapackages) and
# their files; FAULT changes one answer.
CHROOT = r"""#!/bin/bash
root=$1; shift 2
while [ "$1" = -u ]; do shift 2; done
while [[ $1 == *=* ]]; do shift; done
tool=$1; shift
case $tool in
dpkg-query) grep linux- "$root/packages" ;;
apt-get)
  simulate=; names=()
  for word in "$@"; do case $word in -s) simulate=1 ;; -*|remove) ;; *) names+=("$word") ;; esac; done
  names+=(linux-image-generic)
  if [ -n "$simulate" ]; then
    printf 'Purg %s [1]\n' "${names[@]}"
    [ "${FAULT:-}" != another ] || echo 'Purg openssh-server [1]'
    [ "${FAULT:-}" != installs ] || echo 'Inst linux-image-7.0.0-31-generic (1)'
    exit 0
  fi
  echo removed >> "$root/calls"
  [ "${FAULT:-}" != kept-package ] || exit 0
  for name in "${names[@]}"; do sed -i "/ $name\$/d" "$root/packages"; done
  rm -f "$root"/boot/*-7.0.0-30-generic
  [ "${FAULT:-}" = kept-modules ] || rm -rf "$root/usr/lib/modules/7.0.0-30-generic"
  ;;
*) echo "unexpected: $tool" >&2; exit 9 ;;
esac
"""
PACKAGES = """installed linux-base
installed linux-headers-7.0.0-30
installed linux-headers-7.0.0-30-generic
installed linux-headers-7.0.0-56
installed linux-headers-7.0.0-56-generic
installed linux-image-7.0.0-30-generic
installed linux-image-7.0.0-56-generic
installed linux-image-generic
installed linux-libc-dev
config-files linux-modules-7.0.0-30-generic
installed linux-modules-7.0.0-56-generic
not-installed linux-image-7.0.0-14-generic
"""


@pytest.fixture
def image(tmp_path):
    root = tmp_path / "root"
    (root / "boot").mkdir(parents=True)
    for release in (KEPT, OTHER):
        modules = root / "usr/lib/modules" / release
        modules.mkdir(parents=True)
        (modules / "modules.dep").write_text("dm-verity.ko:\n")
        for name in ("vmlinuz", "initrd.img", "System.map", "config"):
            (root / "boot" / f"{name}-{release}").write_text(release)
    (root / "packages").write_text(PACKAGES)
    (root / "calls").write_text("")
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "chroot").write_text(CHROOT)
    (tools / "chroot").chmod(0o755)
    return root


def _run(root, *, release=KEPT, fault=""):
    return subprocess.run(
        ["/bin/bash", str(SCRIPT), str(root), release],
        env={"PATH": f"{root.parent / 'bin'}{os.pathsep}/usr/bin:/bin", "FAULT": fault},
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_only_the_class_kernel_stays(image):
    result = _run(image)
    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in (image / "boot").iterdir()) == [
        f"System.map-{KEPT}",
        f"config-{KEPT}",
        f"initrd.img-{KEPT}",
        f"vmlinuz-{KEPT}",
    ]
    assert [path.name for path in (image / "usr/lib/modules").iterdir()] == [KEPT]
    left = [line.split()[1] for line in (image / "packages").read_text().splitlines()]
    assert "linux-base" in left and "linux-libc-dev" in left
    assert f"linux-image-{KEPT}" in left and "linux-headers-7.0.0-56" in left
    assert not [name for name in left if "7.0.0-30" in name]
    # Again: nothing to remove, nothing run.
    calls = (image / "calls").read_text()
    again = _run(image)
    assert again.returncode == 0 and "removed: nothing" in again.stdout
    assert (image / "calls").read_text() == calls


@pytest.mark.parametrize(
    "fault, reason, ran",
    [
        ("another", "would also change: Purg openssh-server", False),
        ("installs", "would also change: Inst linux-image-7.0.0-31-generic", False),
        ("kept-package", "packages of another kernel are left", True),
        (
            "kept-modules",
            f"another kernel is left: /usr/lib/modules/{OTHER}",
            True,
        ),
    ],
)
def test_a_removal_that_does_more_or_less_fails_the_build(image, fault, reason, ran):
    result = _run(image, fault=fault)
    assert result.returncode == 1 and reason in result.stderr, result.stderr
    assert bool((image / "calls").read_text()) is ran


@pytest.mark.parametrize(
    "name", [f"boot/vmlinuz-{KEPT}", f"boot/initrd.img-{KEPT}", "modules"]
)
def test_nothing_is_removed_while_the_class_kernel_is_incomplete(image, name):
    path = f"usr/lib/modules/{KEPT}/modules.dep" if name == "modules" else name
    (image / path).unlink()
    result = _run(image)
    assert result.returncode == 1 and "is not complete" in result.stderr
    assert (image / "calls").read_text() == ""
    assert (image / f"boot/vmlinuz-{OTHER}").exists()


def test_the_task_runs_for_images_that_boot_a_newer_kernel_than_the_snapshots():
    role = yaml.safe_load(DM_VERITY.read_text())
    body = next(task["block"] for task in role[0]["block"] if "block" in task)
    names = [task["name"] for task in body]
    task = body[
        names.index("Remove the apt snapshot's kernel from an image that boots a newer one")
    ]
    # After the chroot's own packages, before the kernel module checks, the RTMR3 baseline and the initramfs.
    assert (
        names.index("Install verity + overlayroot packages in the chroot") + 1
        == names.index(task["name"])
        < names.index("Re-bake the RTMR3 canonical baseline against the final rootfs")
        < names.index("Regenerate initramfs (reproducible) + grub in the chroot")
    )
    assert task["ansible.builtin.command"]["argv"][1:] == [
        "{{ repo_root }}/guest-tools/scripts/remove-other-kernels.sh",
        "{{ verity_root_mount }}",
        "{{ dmv_kernel_release | trim }}",
    ]
    environment = Environment()
    environment.filters["bool"] = bool

    def runs(
        version,
        managed_bare_metal,
        packages={"version": "7.0.0-56.56"},
        cpu_only=True,
        stage0_gpu=False,
    ):
        return all(
            environment.compile_expression(condition)(
                native_kernel_packages=packages,
                guest_native_kernel_version=version,
                dmv_managed_bare_metal=managed_bare_metal,
                cpu_only=cpu_only,
                owner_vm_stage0_gpu=stage0_gpu,
            )
            for condition in task["when"]
        )

    assert runs("7.0.0-56.56", False)
    assert not runs("7.0.0-56.56", True)
    assert not runs("7.0.0-56.56", False, cpu_only=False)
    assert not runs("7.0.0-56.56", False, stage0_gpu=True)
    assert not runs("7.0.0-30.30", False)
    assert not runs("7.0.0-30.30", False, {})
