#!/usr/bin/env bash
set -euo pipefail

# build-tdx-measure.sh [--cache-dir DIR] [OUTPUT]
# Builds tdx-measure (the chutes-tdx-measure submodule) in the digest-pinned Rust image with cargo build
# --locked and installs it at OUTPUT (default guest-tools/tdx-measure/target/chutes/tdx-measure) with
# OUTPUT.sha256. --cache-dir DIR keeps the binary under a key over the source tree, this script and the
# architecture; a cached binary is installed only if it matches its stored sha256.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
SOURCE="$REPO_ROOT/guest-tools/tdx-measure"
CACHE_DIR=
if [[ "${1:-}" == --cache-dir ]]; then
  [[ $# -ge 2 && -n "$2" ]] || {
    echo "ERROR: --cache-dir needs a directory" >&2
    exit 1
  }
  CACHE_DIR=$2
  shift 2
fi
OUTPUT="${1:-$SOURCE/target/chutes/tdx-measure}"
RUST_IMAGE="rust:1.88.0-bookworm@sha256:af306cfa71d987911a781c37b59d7d67d934f49684058f96cf72079c3626bfe0"

[[ -f "$SOURCE/CHUTES-UPSTREAM.md" ]] || {
  echo "ERROR: guest-tools/tdx-measure/CHUTES-UPSTREAM.md is missing (git submodule update --init --recursive)" >&2
  exit 1
}
command -v docker >/dev/null || {
  echo "ERROR: docker is required to build the pinned tdx-measure binary" >&2
  exit 1
}

output_dir="$(dirname "$OUTPUT")"
mkdir -p "$output_dir"

cache_key() {
  {
    echo "chutes.tdx-measure-binary-cache v1"
    echo "arch $(uname -m)"
    echo "script $(sha256sum < "${BASH_SOURCE[0]}" | awk '{print $1}')"
    (
      cd "$SOURCE"
      find . -path ./target -prune -o -type l -printf 'link %p -> %l\n' | LC_ALL=C sort
      find . -path ./target -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum --
    )
  } | sha256sum | awk '{print $1}'
}

if [[ -n "$CACHE_DIR" ]]; then
  [[ -d "$CACHE_DIR" && ! -L "$CACHE_DIR" ]] || {
    echo "ERROR: tdx-measure cache directory $CACHE_DIR is not a directory" >&2
    exit 1
  }
  key="$(cache_key)"
  entry="$CACHE_DIR/$key"
  if [[ -e "$entry" || -L "$entry" ]]; then
    [[ -d "$entry" && ! -L "$entry" && -f "$entry/tdx-measure" && ! -L "$entry/tdx-measure" \
      && -f "$entry/tdx-measure.sha256" && ! -L "$entry/tdx-measure.sha256" ]] || {
      echo "ERROR: TDX-MEASURE-CACHE refused key=$key: $entry is not a complete cache entry" >&2
      exit 1
    }
    stored="$(cat "$entry/tdx-measure.sha256")"
    [[ "$stored" =~ ^[0-9a-f]{64}$ ]] || {
      echo "ERROR: TDX-MEASURE-CACHE refused key=$key: the stored sha256 is malformed" >&2
      exit 1
    }
    install -m 0755 "$entry/tdx-measure" "$OUTPUT"
    actual="$(sha256sum "$OUTPUT" | awk '{print $1}')"
    [[ "$actual" == "$stored" ]] || {
      rm -f "$OUTPUT"
      echo "ERROR: TDX-MEASURE-CACHE refused key=$key: the cached binary's sha256 $actual is not its stored $stored" >&2
      exit 1
    }
    echo "$actual" > "$OUTPUT.sha256"
    echo "TDX-MEASURE-CACHE hit key=$key sha256=$actual"
    echo "$OUTPUT"
    exit 0
  fi
fi

target_dir="$(mktemp -d "$output_dir/.tdx-measure-target.XXXXXX")"
store_dir=
cleanup() {
  rm -rf "$target_dir"
  if [[ -n "$store_dir" ]]; then rm -rf "$store_dir"; fi
}
trap cleanup EXIT

docker run --rm \
  --user "$(id -u):$(id -g)" \
  --env CARGO_HOME=/target/cargo-home \
  --volume "$SOURCE:/src:ro" \
  --volume "$target_dir:/target" \
  --workdir /src \
  "$RUST_IMAGE" \
  cargo build --locked --release --manifest-path cli/Cargo.toml --target-dir /target

binary="$target_dir/release/tdx-measure"
[[ -x "$binary" ]] || {
  echo "ERROR: Rust build produced no tdx-measure binary" >&2
  exit 1
}
if [[ -n "$CACHE_DIR" ]]; then
  built="$(sha256sum "$binary" | awk '{print $1}')"
  store_dir="$(mktemp -d "$CACHE_DIR/.tmp-$key.XXXXXX")"
  install -m 0755 "$binary" "$store_dir/tdx-measure"
  [[ "$(sha256sum "$store_dir/tdx-measure" | awk '{print $1}')" == "$built" ]] || {
    echo "ERROR: TDX-MEASURE-CACHE the stored copy differs from the built binary" >&2
    exit 1
  }
  echo "$built" > "$store_dir/tdx-measure.sha256"
  mv -T "$store_dir" "$entry"
  store_dir=
fi
install -m 0755 "$binary" "$OUTPUT"
sha256sum "$OUTPUT" | awk '{print $1}' > "$OUTPUT.sha256"
if [[ -n "$CACHE_DIR" ]]; then
  echo "TDX-MEASURE-CACHE miss key=$key sha256=$(cat "$OUTPUT.sha256") stored $entry"
fi
echo "$OUTPUT"
