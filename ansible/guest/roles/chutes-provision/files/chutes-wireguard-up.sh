#!/bin/bash
# All interface operations and persisted state changes share the placement sidecar lock.
set -euo pipefail
exec /opt/chutes-guest/venv/bin/python -m chutes_guest_common.wg_service start
