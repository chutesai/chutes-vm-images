#!/bin/bash
# install-only-kernel.sh RELEASE VERSION VMLINUZ_SHA256 DIRECTORY
#
# Runs inside the base image (virt-customize, before its first boot). Installs the kernel packages in DIRECTORY and
# removes every other kernel with its modules, headers and tools, and the metapackages that would bring one back.
# Everything else stays: a package only those metapackages asked for (thermald) is marked as installed on
# purpose, or the build's later autoremove would take it. The step runs without a network, so apt can take nothing
# but DIRECTORY's files. An image that is not left with exactly RELEASE is refused.
set -euo pipefail
release=${1:?} version=${2:?} digest=${3:?} directory=${4:?}
abi=${release%-*}
export DEBIAN_FRONTEND=noninteractive LC_ALL=C

fail() {
  echo "install-only-kernel: $*" >&2
  exit 1
}

# Every installed kernel package: images, modules, headers and tools by version, and the metapackages.
kernel_packages() {
  dpkg-query -W -f '${db:Status-Abbrev}\t${Package}\n' |
    awk -F '\t' '$1 ~ /^i/ && $2 ~ /^linux-(image|modules|modules-extra|main-modules|headers|tools|cloud-tools|generic|virtual)(-|$)/ {print $2}' |
    grep -vE '^linux-(cloud-)?tools-common$' || true
}

# The packages autoremove would take now.
orphans() { apt-get -q -s autoremove | awk '$1 == "Remv" {print $2}' | sort -u; }

apt-get -q -y -o Dpkg::Options::=--force-confnew install "$directory"/*.deb
mapfile -t others < <(kernel_packages | grep -vE -- "-${abi//./\\.}(-generic)?\$" || true)
if ((${#others[@]})); then
  before=$(orphans)
  apt-get -q -y purge "${others[@]}"
  mapfile -t kept < <(comm -13 <(printf '%s\n' "$before") <(orphans))
  if ((${#kept[@]})); then
    apt-mark manual "${kept[@]}"
  fi
fi

[ "$(dpkg-query -W -f '${Version}' "linux-image-$release")" = "$version" ] || fail "linux-image-$release is not $version"
[ "$(sha256sum "/boot/vmlinuz-$release" | cut -d ' ' -f 1)" = "$digest" ] || fail "/boot/vmlinuz-$release is not the pinned file"
shopt -s nullglob
kernels=(/boot/vmlinuz-* /boot/initrd.img-*)
[ "${kernels[*]}" = "/boot/vmlinuz-$release /boot/initrd.img-$release" ] || fail "/boot holds ${kernels[*]:-no kernel}"
modules=(/usr/lib/modules/*)
[ "${modules[*]}" = "/usr/lib/modules/$release" ] || fail "/usr/lib/modules holds ${modules[*]:-nothing}"
