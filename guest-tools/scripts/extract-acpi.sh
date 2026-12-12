#!/usr/bin/env bash
set -euo pipefail

# Generic Q35 firmware diagnostic only. The production TDX topology (built by chutes.guest) changes the
# measured tables, so this refuses to run without CHUTES_ALLOW_NON_PRODUCTION_ACPI_DUMP=1.
if [[ "${CHUTES_ALLOW_NON_PRODUCTION_ACPI_DUMP:-}" != "1" ]]; then
  cat >&2 <<'EOF'
ERROR: extract-acpi.sh does not reproduce the production chutes.guest topology.
It cannot produce or validate a TDX launch measurement. Release measurements are
predicted offline (guest-tools/scripts/tdx-predict-measurements.py) and compared
with a launched VM's verified attestation quote.

For a generic Q35 firmware diagnostic only, set:
  CHUTES_ALLOW_NON_PRODUCTION_ACPI_DUMP=1
EOF
  exit 2
fi

TDX_FIRMWARE="${TDX_FIRMWARE:-firmware/OVMF.inteltdx.fd}"
OUT_DIR="${OUT_DIR:-diagnostics/acpi}"
OUT_FILE="${OUT_DIR}/q35-firmware-diagnostic.dtb"
MEM="${MEM:-1G}"
VCPUS="${VCPUS:-1}"

if [[ ! -s "$TDX_FIRMWARE" ]]; then
  echo "ERROR: TDX firmware not found or empty at $TDX_FIRMWARE" >&2
  exit 1
fi
if [[ ! "$MEM" =~ ^[1-9][0-9]*[GM]$ ]]; then
  echo "ERROR: MEM must be a positive QEMU size ending in G or M" >&2
  exit 1
fi
if [[ ! "$VCPUS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: VCPUS must be a positive integer" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
echo "Generating NON-PRODUCTION generic Q35 firmware diagnostic: $OUT_FILE"

# Not the pinned launch machine string (host-tools/scripts/chutes/guest/machine.py): stock Q35 tables only.
timeout 20 qemu-system-x86_64 \
  -accel kvm \
  -machine "q35,kernel_irqchip=split,dumpdtb=${OUT_FILE}" \
  -m "$MEM" \
  -smp "$VCPUS" \
  -cpu host \
  -bios "$TDX_FIRMWARE" \
  -nodefaults \
  -vga none \
  -nographic \
  -serial none \
  -monitor none \
  -no-reboot \
  -S

if [[ ! -s "$OUT_FILE" ]]; then
  echo "ERROR: Q35 firmware diagnostic was not produced: $OUT_FILE" >&2
  exit 1
fi

echo "Diagnostic complete: $OUT_FILE"
