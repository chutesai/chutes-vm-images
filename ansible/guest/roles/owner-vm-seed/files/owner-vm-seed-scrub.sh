#!/bin/bash
# owner-vm-seed-scrub.sh <seed root>
# Remove the bytecode the seed's maintainer scripts compile (PYTHONDONTWRITEBYTECODE cannot stop
# them) before the reconstruction, which refuses any; then check none is left.
set -euo pipefail

root=${1:?seed root}
[ -d "$root/etc" ] && [ -d "$root/usr" ] || { echo "not a seed root: $root" >&2; exit 1; }

find "$root" -xdev -type d -name __pycache__ -prune -exec rm -rf -- {} +
find "$root" -xdev -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete

left=$(find "$root" -xdev \( -name __pycache__ -o -name '*.pyc' -o -name '*.pyo' \) -print -quit)
if [ -n "$left" ]; then
    echo "seed: Python bytecode left after the scrub: ${left#"$root"}" >&2
    exit 1
fi
echo "seed scrubbed: no Python bytecode"
