#!/bin/bash
# remove-other-kernels.sh ROOT RELEASE: leave RELEASE as the only kernel of the finished image mounted at ROOT (its /boot at
# ROOT/boot, with /proc, /sys, /dev and /run bound).
#
# A class whose kernel is newer than the apt snapshot also carries the snapshot's: run-vm installs that one before the
# first boot, and the build VM runs on it, so it can only go from the finished image. Refuses when RELEASE itself is not
# complete, when apt would touch anything but kernel packages, and when anything of another kernel is left.
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: remove-other-kernels.sh ROOT RELEASE" >&2; exit 2; }
root=$1 release=$2
die() { echo "ERROR: $*" >&2; exit 1; }
in_root() { chroot "$root" /usr/bin/env -u TMPDIR -u TMP -u TEMP LC_ALL=C DEBIAN_FRONTEND=noninteractive "$@"; }
# The installed packages that carry a kernel's ABI in their name: images, modules, headers, tools.
kernels() {
  # shellcheck disable=SC2016 # dpkg-query's own fields
  in_root dpkg-query -W -f '${db:Status-Status} ${Package}\n' 'linux-*' |
    awk '$1 != "not-installed" && $2 ~ /-[0-9]+\.[0-9]+\.[0-9]+-[0-9]+(-|$)/ { print $2 }'
}
others() { kernels | grep -vE -- "-${abi//./\\.}(-|\$)" || true; }

[[ $release =~ ^([0-9]+\.[0-9]+\.[0-9]+-[0-9]+)-[a-z]+$ ]] || die "unparseable kernel release '$release'"
abi=${BASH_REMATCH[1]}
for file in "boot/vmlinuz-$release" "boot/initrd.img-$release" "usr/lib/modules/$release/modules.dep"; do
  [ -s "$root/$file" ] || die "the kernel $release is not complete: no /$file"
done

mapfile -t packages < <(others)
if [ ${#packages[@]} -gt 0 ]; then
  plan=$(in_root apt-get -s -y --purge remove "${packages[@]}")
  unexpected=$(awk '$1 == "Inst" || ($1 ~ /^(Remv|Purg)$/ && $2 !~ /^linux-/) { print }' <<< "$plan")
  [ -z "$unexpected" ] || die "removing ${packages[*]} would also change: $unexpected"
  in_root apt-get -q -y --purge remove "${packages[@]}"
fi

left=$(others)
[ -z "$left" ] || die "packages of another kernel are left: $left"
shopt -s nullglob
for path in "$root"/usr/lib/modules/* "$root"/boot/{vmlinuz,initrd.img,System.map,config}-*; do
  case "${path##*/}" in
    "$release"|vmlinuz-"$release"|initrd.img-"$release"|System.map-"$release"|config-"$release") ;;
    *) die "a file of another kernel is left: ${path#"$root"}" ;;
  esac
done
echo "the only kernel is $release; removed: ${packages[*]:-nothing}"
