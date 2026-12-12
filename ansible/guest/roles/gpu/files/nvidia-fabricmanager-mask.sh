#!/usr/bin/env bash
# Mask nvidia-fabricmanager without an NVSwitch (lspci sees it even without device nodes).

set -euo pipefail

LOG_TAG="nvidia-fabricmanager-mask"

log() {
    local msg="$1"
    echo "[${LOG_TAG}] ${msg}"
    logger -t "${LOG_TAG}" "${msg}" >/dev/null 2>&1 || true
}

have_nvswitch() {
    lspci -nn 2>/dev/null | grep -i nvidia | grep -qi nvswitch
}

if have_nvswitch; then
    exit 0
fi

log "No NVSwitch PCI devices detected (lspci); stopping and masking nvidia-fabricmanager"
systemctl stop nvidia-fabricmanager || true
systemctl mask --runtime nvidia-fabricmanager || true
exit 0
