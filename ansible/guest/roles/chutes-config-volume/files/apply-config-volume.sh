#!/bin/bash
# Bare-metal per-TD bootstrap: apply the host-authored config volume (label tdx-config: static
# network, launch reservation, server id) before chutes-agent starts. No volume on GCP: a no-op.
# The volume is untrusted: mounted ro,nosuid,nodev,noexec,nosymfollow, and every entry goes through
# the measured parser chutes_guest_common.config_volume; a refusal powers the guest off.
set -eu

# Overridable for tests only; the unit runs with a clean environment.
DEV=${CHUTES_CONFIG_DEV:-/dev/disk/by-label/tdx-config}
RT=${CHUTES_RUNTIME_ENV:-/etc/chutes-agent/runtime.env}
NETPLAN_DIR=${CHUTES_NETPLAN_DIR:-/etc/netplan}
PY=${CHUTES_CONFIG_PYTHON:-/opt/chutes-guest/venv/bin/python}
# -B: no __pycache__ in the measured /opt tree before rtmr3-extend runs (see chutes-scratch-setup).
HOSTNAME_FILE=${CHUTES_HOSTNAME_FILE:-/etc/hostname}
KERNEL_HOSTNAME_FILE=${CHUTES_KERNEL_HOSTNAME_FILE:-/proc/sys/kernel/hostname}
GPU_ARTIFACT=/etc/chutes-gpu/artifact-source.json
TEST_DEVICE_OVERRIDE=${CHUTES_CONFIG_DEV+x}

log() { echo "config-volume: $*" >&2; }

# Any form counts as present (FIFO, directory, dangling link), so the parser refuses it.
present() { [ -e "$1" ] || [ -L "$1" ]; }

device_ready() {
    if [ "$TEST_DEVICE_OVERRIDE" = "x" ]; then
        [ -e "$DEV" ]
    else
        [ -b "$DEV" ]
    fi
}
attempt=0
while [ -f "$GPU_ARTIFACT" ] && [ "$attempt" -lt 20 ] && ! device_ready; do
    udevadm settle --timeout=1 2>/dev/null || true
    sleep 1
    attempt=$((attempt + 1))
done
if ! device_ready; then
    if [ -f "$GPU_ARTIFACT" ]; then
        log "FAILED: required GPU tdx-config volume did not appear"
        exit 1
    fi
    log "no tdx-config volume present; using cloud metadata defaults (no-op)"
    exit 0
fi

MNT=$(mktemp -d)
cleanup() { umount "$MNT" 2>/dev/null || true; rmdir "$MNT" 2>/dev/null || true; }
trap cleanup EXIT

if ! mount -o ro,nosuid,nodev,noexec,nosymfollow -t ext4 "$DEV" "$MNT"; then
    log "FAILED to mount present Model-B config volume $DEV"
    exit 1
fi

# Render the guest's own netplan from the host's (one NIC, one /24 outside the overlay, one route).
# A volume without network-config.yaml is refused: host DHCP could push routes into the overlay.
# Generate only; networkd applies it (netplan apply hangs this early in boot).
if ! present "$MNT/network-config.yaml"; then
    log "FAILED: the config volume carries no network-config.yaml (its producer always writes one)"
    exit 1
fi
if ! "$PY" -B -m chutes_guest_common.config_volume netplan "$MNT" "$NETPLAN_DIR/60-chutes-config.yaml"; then
    log "FAILED: the config volume's network-config.yaml is outside the producer's grammar"
    exit 1
fi
rm -f "$NETPLAN_DIR/00-chutes.yaml"
if ! timeout 15 netplan generate 2>/dev/null; then
    log "FAILED to render required Model-B network configuration"
    exit 1
fi
log "rendered static network from config volume"

# Hostname: one RFC 1123 label; write the files directly (hostnamectl blocks this early).
if present "$MNT/hostname"; then
    if ! hn=$("$PY" -B -m chutes_guest_common.config_volume hostname "$MNT"); then
        log "FAILED: the config volume's hostname is not one RFC 1123 label"
        exit 1
    fi
    printf '%s\n' "$hn" > "$HOSTNAME_FILE"
    printf '%s\n' "$hn" > "$KERNEL_HOSTNAME_FILE" 2>/dev/null || true
fi

# Allowlist, not denylist: only the routing/identity keys the host producer writes reach runtime.env,
# compared after normalizing to CHUTES_*. The validator CA, TLS toggles, cosign key and validator
# origins come only from the measured image. A new key needs this list and the producer changed together.
install -d -m 755 "$(dirname "$RT")"
: > "$RT"
chmod 600 "$RT"
is_allowed() {
    case "$1" in
        CHUTES_SERVER_ID | \
        CHUTES_EXTERNAL_HOST | CHUTES_EXTERNAL_PORTS | CHUTES_TEE_ENDPOINTS | \
        CHUTES_METADATA_ROLE | CHUTES_METADATA_FILESYSTEM_ID | CHUTES_METADATA_WRITER_GENERATION | CHUTES_STORAGE_ROLE | CHUTES_LAUNCH_RESERVATION | CHUTES_RESERVATION_ID | \
        CHUTES_RESERVATION_SHA256 | CHUTES_RELEASE_TARGET_SHA256 | \
        CHUTES_LAUNCH_NONCE | CHUTES_BOOT_GENERATION | CHUTES_LAUNCH_PROFILE_ID | \
        CHUTES_RUNNING_IMAGE_SHA256 | CHUTES_RUNNING_IMAGE_VERSION | \
        CHUTES_RUNNING_RELEASE_ID | CHUTES_PROCESS_INCARNATION | \
        CHUTES_COMPUTE_TYPE | CHUTES_MANAGEMENT_MODE | \
        CHUTES_GPU_ALLOCATION_GROUP_ID | CHUTES_GPU_ALLOCATION_GROUP_GENERATION | \
        CHUTES_GPU_RESERVATION_GENERATION | CHUTES_ASSIGNED_GPU_BDFS | \
        CHUTES_ASSIGNED_GPU_UUIDS | CHUTES_ASSIGNED_GPU_IDENTIFIERS | \
        CHUTES_ASSIGNED_GPU_ATTESTATION_CERTIFICATE_SHA256S | \
        CHUTES_GPU_TOPOLOGY_FINGERPRINT | CHUTES_GPU_PROFILE_ID | \
        CHUTES_GPU_PROFILE_CONTRACT_SHA256 | \
        CHUTES_GPU_RELEASE_ID | CHUTES_GPU_QEMU_SHA256 | CHUTES_GPU_TDVF_SHA256 | \
        CHUTES_GPU_KERNEL_SHA256 | CHUTES_GPU_INITRD_SHA256 | \
        CHUTES_GPU_MODE_CMDLINE_SHA256 | CHUTES_GPU_RESERVATION_CLAIMS_B64 | \
        CHUTES_GPU_SIGNED_CLAIMS_ENVELOPE_B64 | \
        CHUTES_GPU_HOST_ID | CHUTES_GPU_HOST_KEY_GENERATION | \
        CHUTES_GPU_WORKLOAD_OWNER | CHUTES_GPU_QEMU_PACKAGE_VERSION | \
        CHUTES_GPU_MACHINE_TYPE | CHUTES_GPU_KERNEL_MEASUREMENT_MODE | \
        CHUTES_GPU_IMAGE_SHA256 | CHUTES_GPU_IMAGE_VERSION | \
        CHUTES_GPU_LEGACY_VM_NAME | CHUTES_GPU_LEGACY_MIGRATION_ID | \
        CHUTES_GPU_CHUTE_ID | CHUTES_GPU_JOB_ID | \
        CHUTES_GPU_CONTAINER_REPOSITORY | CHUTES_GPU_CONTAINER_MANIFEST_DIGEST | \
        CHUTES_GPU_DESCRIPTOR_CLOSURE_SHA256 | CHUTES_GPU_ALLOWED_MANIFESTS_B64 | \
        CHUTES_GPU_ALLOWED_BLOBS_B64 | CHUTES_GPU_ALLOWED_MANIFEST_TAGS_B64 | \
        CHUTES_GPU_MANIFEST_TAG_DIGESTS_B64 | CHUTES_MINER_HOURLY_COST)
            return 0 ;;
    esac
    return 1
}
# The parser checks every allowed entry (one regular single-link file, at most 1 MiB, one printable
# line, the host agent's grammar) and refuses two names for one variable; others are only logged.
entries=()
for f in "$MNT"/[Cc][Hh][Uu][Tt][Ee][Ss]-*; do
    present "$f" || continue
    var=$(basename "$f" | tr 'a-z-' 'A-Z_')
    if ! is_allowed "$var"; then
        log "ignoring host-supplied $(basename "$f") -> $var (not in the config-volume allowlist)"
        continue
    fi
    entries+=("$(basename "$f")=$var")
done
if ! "$PY" -B -m chutes_guest_common.config_volume runtime-env "$MNT" "$RT" ${entries[@]+"${entries[@]}"}; then
    log "FAILED: a config-volume runtime entry is outside the producer's grammar"
    exit 1
fi
if [ -f "$GPU_ARTIFACT" ]; then
    for required in \
        CHUTES_SERVER_ID \
        CHUTES_LAUNCH_RESERVATION \
        CHUTES_COMPUTE_TYPE \
        CHUTES_MANAGEMENT_MODE; do
        grep -Eq "^${required}=.+" "$RT" || {
            log "FAILED: required GPU runtime key $required is absent"
            exit 1
        }
    done
    grep -qx 'CHUTES_COMPUTE_TYPE=gpu' "$RT" || {
        log "FAILED: GPU runtime compute type is invalid"
        exit 1
    }
    grep -Eq '^CHUTES_MANAGEMENT_MODE=(platform|miner)$' "$RT" || {
        log "FAILED: GPU runtime management mode is invalid"
        exit 1
    }
fi
log "wrote validated agent runtime environment to $RT"
