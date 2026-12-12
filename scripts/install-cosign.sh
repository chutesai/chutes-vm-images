#!/usr/bin/env bash
# Install cosign v2.6.3 (linux-amd64, the release binary, checked by sha256) as DIR/cosign.
#   scripts/install-cosign.sh DIR
set -euo pipefail
dir=${1:?directory}
sha256=7c78a7f2efc00088bd788a758db6e0928e79f3e0eb83eb5d3c499ed98da4c4f4
url=https://github.com/sigstore/cosign/releases/download/v2.6.3/cosign-linux-amd64
mkdir -p "$dir"
curl -fsSL --retry 5 -o "$dir/cosign.part" "$url"
[ "$(sha256sum < "$dir/cosign.part" | cut -c1-64)" = "$sha256" ] || { echo "cosign sha256 mismatch" >&2; exit 1; }
chmod 0755 "$dir/cosign.part"
mv "$dir/cosign.part" "$dir/cosign"
"$dir/cosign" version 2>/dev/null | grep -i gitversion
