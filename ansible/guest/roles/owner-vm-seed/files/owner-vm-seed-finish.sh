#!/bin/bash
# owner-vm-seed-finish.sh <seed root> <archive URL> <security URL> <suite>
# Offline edits of the bootstrapped seed tree (nothing in it runs); stage 0 applies the per-volume
# integration at every first claim.
set -euo pipefail

root=${1:?seed root}
archive=${2:?archive URL}
security=${3:?security URL}
suite=${4:?suite}
[ -d "$root/etc" ] && [ -x "$root/usr/lib/systemd/systemd" ] || { echo "not a seed root: $root" >&2; exit 1; }

enable() { # unit target
    local unit=$1 target=$2 path
    for path in "/usr/lib/systemd/system/$unit" "/lib/systemd/system/$unit"; do
        if [ -e "$root$path" ]; then
            mkdir -p "$root/etc/systemd/system/$target.wants"
            ln -sfn "$path" "$root/etc/systemd/system/$target.wants/$unit"
            return 0
        fi
    done
    echo "seed: no unit $unit" >&2
    exit 1
}
mask() {
    ln -sfn /dev/null "$root/etc/systemd/system/$1"
}

# Networking: systemd-networkd (stage 0 writes the boot's netplan to /run), resolved, timesyncd.
enable systemd-networkd.service multi-user.target
enable systemd-networkd.socket sockets.target
enable systemd-networkd-wait-online.service network-online.target
enable systemd-resolved.service multi-user.target
enable systemd-timesyncd.service sysinit.target
ln -sfn ../run/systemd/resolve/stub-resolv.conf "$root/etc/resolv.conf"
rm -f "$root"/etc/netplan/*.yaml

# Bare-metal console masks the owner may undo (the stage-0 kernel line carries none).
mask getty@tty1.service
mask autovt@.service

# First boot of every volume: an empty machine-id; no host key (stage 0 writes a fresh one).
: > "$root/etc/machine-id"
rm -f "$root/var/lib/dbus/machine-id" "$root"/etc/ssh/ssh_host_*

printf 'owner-vm\n' > "$root/etc/hostname"
printf '127.0.0.1 localhost\n127.0.1.1 owner-vm\n::1 localhost ip6-localhost ip6-loopback\n' > "$root/etc/hosts"
printf '/dev/mapper/owner-root / ext4 errors=remount-ro 0 0\n' > "$root/etc/fstab"

# The owner's apt sources: the public archive (the build's snapshot stays out of the seed).
rm -f "$root/etc/apt/sources.list" "$root"/etc/apt/sources.list.d/*
cat > "$root/etc/apt/sources.list.d/ubuntu.sources" <<EOF
Types: deb
URIs: $archive
Suites: $suite $suite-updates $suite-backports
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: $security
Suites: $suite-security
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF

# Root: key login only (stage 0 writes /run/chutes-owner/ssh/root at every unlock), bash.
sed -i -E 's#^(root:[^:]*:[^:]*:[^:]*:[^:]*:[^:]*:)[^:]*$#\1/bin/bash#' "$root/etc/passwd"
sed -i -E 's#^root:[^:]*:#root:*:#' "$root/etc/shadow"

# No build-run state. apt's archive directory is emptied as the guest seal empties it (the
# reconstruction refuses anything else there).
rm -rf "$root"/var/lib/apt/lists/* "$root"/var/cache/apt/*.bin \
    "$root"/var/cache/debconf/*-old "$root"/var/log/*.log "$root"/var/log/apt/* "$root"/tmp/* "$root"/var/tmp/*
if [ -d "$root/var/cache/apt/archives" ]; then
    find "$root/var/cache/apt/archives" -xdev -mindepth 1 -delete
fi

# What the seed must and must not hold. The power button powers the owner OS off (logind, its bus
# and the power-switch udev rule).
for path in usr/lib/systemd/system/systemd-logind.service usr/lib/systemd/system/dbus.socket \
    usr/lib/udev/rules.d/70-power-switch.rules; do
    [ -e "$root/$path" ] || { echo "seed: missing $path (power key)" >&2; exit 1; }
done
for unit in systemd-logind.service dbus.socket dbus.service; do
    [ "$(readlink "$root/etc/systemd/system/$unit" 2>/dev/null)" != /dev/null ] || { echo "seed: $unit is masked" >&2; exit 1; }
done
if grep -hsE '^[[:space:]]*HandlePowerKey[[:space:]]*=' "$root/etc/systemd/logind.conf" "$root"/etc/systemd/logind.conf.d/*.conf \
    "$root"/usr/lib/systemd/logind.conf.d/*.conf | grep -vqE '=[[:space:]]*poweroff[[:space:]]*$'; then
    echo "seed: logind does not power off on the power key" >&2
    exit 1
fi

for path in usr/sbin/sshd usr/bin/dockerd usr/lib/systemd/system/systemd-networkd.service etc/os-release; do
    [ -e "$root/$path" ] || { echo "seed: missing $path" >&2; exit 1; }
done
# dmsetup's device-mapper rules keep /dev/mapper/owner-root across change uevents.
for path in usr/sbin/dmsetup usr/lib/udev/rules.d/55-dm.rules usr/lib/udev/rules.d/60-persistent-storage-dm.rules; do
    [ -e "$root/$path" ] || { echo "seed: missing $path (device-mapper udev rules)" >&2; exit 1; }
done
for path in usr/bin/cloud-init usr/bin/google_guest_agent usr/bin/chutes-agent; do
    [ ! -e "$root/$path" ] || { echo "seed: must not carry $path" >&2; exit 1; }
done
if compgen -G "$root/boot/vmlinuz*" > /dev/null || compgen -G "$root/usr/lib/modules/*" > /dev/null; then
    echo "seed: must not carry a kernel (stage 0 boots its own)" >&2
    exit 1
fi
echo "seed finished: $(du -sh "$root" | cut -f1)"
