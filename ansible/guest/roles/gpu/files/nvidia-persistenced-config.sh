#!/usr/bin/env bash
set -euo pipefail

LOG_TAG="nvidia-persistenced-config"
DROPIN_DIR="/etc/systemd/system/nvidia-persistenced.service.d"
DROPIN_FILE="${DROPIN_DIR}/override.conf"
MODE="persistence"
REASON="Defaulting to persistence mode"
DETECTION_SOURCE=""

# systemd cannot wait for dev-nvidia0.device (nvidia.ko creates no kernel device). Once the udev
# coldplug replay drained, every NVIDIA GPU function is bound or never will be: fail before writing
# any configuration unless each is bound with its procfs entry by the deadline.
PCI_DEVICES_DIR="/sys/bus/pci/devices"
NVIDIA_DRIVER_DIR="/sys/bus/pci/drivers/nvidia"
NVIDIA_PROCFS_GPUS_DIR="/proc/driver/nvidia/gpus"
READY_TIMEOUT_SECONDS=30

log() {
    local msg="$1"
    echo "[${LOG_TAG}] ${msg}"
    logger -t "${LOG_TAG}" "${msg}" >/dev/null 2>&1 || true
}

fail() {
    log "FATAL: $1" >&2
    exit 1
}

# NVIDIA display controller functions (class 0x03); an NVSwitch is a bridge (0x0680).
nvidia_gpu_functions() {
    local device vendor class
    for device in "${PCI_DEVICES_DIR}"/*; do
        [[ -r "${device}/vendor" && -r "${device}/class" ]] || continue
        read -r vendor <"${device}/vendor"
        read -r class <"${device}/class"
        if [[ "${vendor}" == "0x10de" && "${class}" == 0x03* ]]; then
            printf '%s\n' "${device##*/}"
        fi
    done
}

# The listed GPU functions not (yet) bound to the nvidia driver or without its procfs entry.
unready_gpu_functions() {
    local bdf
    for bdf in "${GPU_FUNCTIONS[@]}"; do
        if [[ ! -e "${NVIDIA_DRIVER_DIR}/${bdf}" || ! -r "${NVIDIA_PROCFS_GPUS_DIR}/${bdf}/information" ]]; then
            printf '%s\n' "${bdf}"
        fi
    done
}

if ! udevadm settle --timeout="${READY_TIMEOUT_SECONDS}"; then
    log "udev queue not drained after ${READY_TIMEOUT_SECONDS} s; checking the NVIDIA driver binding anyway"
fi

mapfile -t GPU_FUNCTIONS < <(nvidia_gpu_functions)
if [[ ${#GPU_FUNCTIONS[@]} -eq 0 ]]; then
    fail "no NVIDIA GPU PCI function is present"
fi
DEADLINE=$((SECONDS + READY_TIMEOUT_SECONDS))
while :; do
    mapfile -t UNREADY < <(unready_gpu_functions)
    if [[ ${#UNREADY[@]} -eq 0 ]]; then
        break
    fi
    if ((SECONDS >= DEADLINE)); then
        fail "NVIDIA GPU function(s) ${UNREADY[*]} not bound to the nvidia driver after ${READY_TIMEOUT_SECONDS} s"
    fi
    sleep 1
done
log "NVIDIA driver bound to ${#GPU_FUNCTIONS[@]} GPU function(s): ${GPU_FUNCTIONS[*]}"

# lspci sees an NVSwitch even without /dev/nvidia-nvswitch* nodes.
have_nvswitch() {
    if lspci -nn 2>/dev/null | grep -i nvidia | grep -qi nvswitch; then
        DETECTION_SOURCE="lspci"
        return 0
    fi
    return 1
}

if have_nvswitch; then
    MODE="uvm"
    if [[ -n "${DETECTION_SOURCE}" ]]; then
        REASON="NVSwitch fabric detected via ${DETECTION_SOURCE}"
    else
        REASON="NVSwitch fabric detected"
    fi
else
    MODE="persistence"
    REASON="No NVSwitch PCI devices detected (lspci); using standard persistence mode"
fi

if [[ "${MODE}" == "uvm" ]]; then
    FLAG="--uvm-persistence-mode"
else
    FLAG="--persistence-mode"
fi

log "${REASON}"
log "Ensuring nvidia-persistenced uses ${FLAG}"

mkdir -p "${DROPIN_DIR}"

# In confidential mode the driver sets the GPUs up one after the other: about 31 s each, 250 s
# measured for eight H200. nvidia-persistenced is up only after the last one.
read -r -d '' DESIRED_CONTENT <<EOF || true
[Unit]
Requires=nvidia-persistenced-config.service
After=nvidia-persistenced-config.service

[Service]
ExecStart=
ExecStart=/usr/bin/nvidia-persistenced ${FLAG} --verbose
TimeoutStartSec=600
EOF

TMP_FILE=$(mktemp)
trap 'rm -f "${TMP_FILE}"' EXIT
printf "%s\n" "${DESIRED_CONTENT}" > "${TMP_FILE}"

NEED_RELOAD=0
if [[ ! -f "${DROPIN_FILE}" ]] || ! cmp -s "${TMP_FILE}" "${DROPIN_FILE}"; then
    install -m 0644 "${TMP_FILE}" "${DROPIN_FILE}"
    NEED_RELOAD=1
    log "Updated ${DROPIN_FILE} for ${MODE} mode"
else
    log "${DROPIN_FILE} already configured for ${MODE} mode"
fi

if [[ ${NEED_RELOAD} -eq 1 ]]; then
    if command -v systemctl >/dev/null 2>&1; then
        systemctl daemon-reload
        log "Reloaded systemd daemon"
    else
        log "systemctl not found; please reload systemd manually"
    fi
fi

exit 0
