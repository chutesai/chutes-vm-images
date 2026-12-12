#!/usr/bin/env bash
# The sandbox-class image build: one GCP build of the sandbox class for one TEE from a clean
# checkout at one commit, producing the image, its provenance and its measurement prediction under
# --out. Every stack value (the validator identity, the sandbox endpoints, the trust anchors) comes
# from the operator's overlays and inputs, or for a site build from the site's committed inventory;
# this script holds none: no project, address, name, path or identity.
#
# Usage (as root on the builder, after its host setup):
#   build.sh --tee tdx|sev-snp --source DIR --out DIR \
#            {--site vms [--variant openshell] | --overlay FILE [--overlay FILE ...]
#             [--extra-var NAME=VALUE ...]} \
#            --python-archive FILE --firmware-index FILE --reference-build FILE \
#            [--prediction-rows JSON] [--timeout DURATION] [--dry-run]
#
#   --tee              the TEE, which selects the class inventory, its output environment and its
#                      default prediction rows, the inventory's shapes (one image and one release
#                      per TEE for its isolated and shared shapes): tdx
#                      (ansible/guest/inventory.sandbox-tdx-gcp.yml, sandbox-gcp-tdx,
#                      4=c3-standard-4 and 8=c3-standard-8:pd1) or sev-snp
#                      (ansible/guest/inventory.sandbox-snp-gcp.yml, sandbox-gcp-snp,
#                      4=n2d-standard-4 and 32=n2d-standard-32)
#   --site             vms: the vms.chutes.ai sandbox site build. The TEE's site inventory
#                      (inventory.sandbox-tdx-gcp-vms.yml or inventory.sandbox-snp-gcp-vms.yml,
#                      output environment sandbox-gcp-tdx-vms or sandbox-gcp-snp-vms) commits the
#                      identity, the endpoints, the trust files and the prediction rows, so
#                      --overlay, --extra-var and --prediction-rows are refused. The staged inputs
#                      below stay, as data only: the CPython archive and the firmware index each
#                      an absolute path of [A-Za-z0-9._/+-], the reference build one 96-hex
#                      uefi_sha384, each passed as one JSON-encoded variable the inventory does
#                      not set, so no input adds a variable or overrides the inventory. A site
#                      inventory that still carries the pending-identity marker is refused.
#   --variant          openshell: the OpenShell variant's site image, TDX and --site vms only
#                      (inventory.sandbox-openshell-tdx-gcp-vms.yml, output environment
#                      sandbox-openshell-gcp-tdx-vms), with every --site rule above
#   --source           a clean chutes-vm-images checkout at the commit to build (checked clean before and
#                      after; the build never writes into it except out/)
#   --out              the output directory; must not exist (outputs are written once)
#   --overlay          an ansible vars file, layered in the order given (the validator identity
#                      overlay, then the sandbox endpoints overlay); required without --site
#   --extra-var        one NAME=VALUE ansible variable an overlay refers to (for example the
#                      directory of the identity's public files)
#   --python-archive   the CPython archive the guest venv is built from
#   --firmware-index   the GCE firmware index the prediction reads
#   --reference-build  the file holding the reference build the prediction compares with (with
#                      --site, exactly its 96 lowercase hex uefi_sha384 and at most one newline)
#   --prediction-rows  the GCP prediction rows (default: the TEE's inventory's shape rows; refused
#                      with --site, whose inventory's rows are the build's). The image's ingress slot
#                      ports follow its shapes: rows without the inventory's shared shape need
#                      --extra-var chutes_ingress_slot_tcp= as well (the sandbox-node renderer
#                      refuses a range that is not the rows' shapes')
#   --dry-run          print the checks and the ansible command, one argument per line; build
#                      nothing
set -Eeuo pipefail

usage() {
  echo "usage: build.sh --tee tdx|sev-snp --source DIR --out DIR" \
    "{--site vms [--variant openshell] | --overlay FILE [--overlay FILE ...]" \
    "[--extra-var NAME=VALUE ...]} --python-archive FILE --firmware-index FILE" \
    "--reference-build FILE [--prediction-rows JSON] [--timeout DURATION] [--dry-run]" >&2
  exit 2
}

# The value a site inventory carries until its identity commit fills it.
PENDING_IDENTITY=PENDING_VMS_SBX_IDENTITY
# A site build's staged inputs as data: a path of these characters only (no space, quote,
# backslash, brace or "=", so it is neither split nor templated) and the reference build's
# uefi_sha384. The character lists are spelled out so no locale widens them.
SITE_PATH='^/[ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._/+-]+$'
UEFI_SHA384='^[0123456789abcdef]{96}$'

tee="" site="" variant="" source_dir="" out="" python_archive="" firmware_index="" reference_build="" rows=""
limit="5h" dry_run=false
overlays=() extra_vars=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --tee) tee=${2:?}; shift 2 ;;
    --site) site=${2:?}; shift 2 ;;
    --variant) variant=${2:?}; shift 2 ;;
    --source) source_dir=${2:?}; shift 2 ;;
    --out) out=${2:?}; shift 2 ;;
    --overlay) overlays+=("${2:?}"); shift 2 ;;
    --extra-var)
      case "${2:-}" in [A-Za-z_]*=*) extra_vars+=("$2") ;; *) usage ;; esac
      shift 2 ;;
    --python-archive) python_archive=${2:?}; shift 2 ;;
    --firmware-index) firmware_index=${2:?}; shift 2 ;;
    --reference-build) reference_build=${2:?}; shift 2 ;;
    --prediction-rows) rows=${2:?}; shift 2 ;;
    --timeout) limit=${2:?}; shift 2 ;;
    --dry-run) dry_run=true; shift ;;
    *) usage ;;
  esac
done
for required in tee source_dir out python_archive firmware_index reference_build; do
  [ -n "${!required}" ] || usage
done
# A site build takes its identity from the site's committed inventory and nothing else; any other
# build names its overlays.
case "$site" in
  "") [ "${#overlays[@]}" -gt 0 ] || usage ;;
  vms)
    [ "${#overlays[@]}" -eq 0 ] && [ "${#extra_vars[@]}" -eq 0 ] || {
      echo "--site $site takes no --overlay or --extra-var: its inventory commits the identity" >&2
      exit 2
    }
    [ -z "$rows" ] || {
      echo "--site $site takes no --prediction-rows: its inventory commits the prediction rows" >&2
      exit 2
    } ;;
  *) usage ;;
esac
# The OpenShell variant is a TDX site image only (no class twin, no SEV-SNP image).
case "$variant" in
  "") ;;
  openshell)
    [ "$site" = vms ] && [ "$tee" = tdx ] || {
      echo "--variant $variant is built with --tee tdx --site vms only" >&2
      exit 2
    } ;;
  *) usage ;;
esac

# The TEE's class inventory, its build_env (the playbook's output directory) and its shapes (the
# class inventory's gcp_prediction_rows); a site build's are the class's with the site's suffix and
# the site inventory's own rows (never passed: --site passes no rows).
# The variant's are its own (inventory.sandbox-<variant>-tdx-gcp-vms.yml,
# sandbox-<variant>-gcp-tdx-vms).
case "$tee" in
  tdx) inventory=inventory.sandbox-${variant:+$variant-}tdx-gcp${site:+-$site}.yml
    env_name=sandbox-${variant:+$variant-}gcp-tdx${site:+-$site}
    default_rows='["4=c3-standard-4", "8=c3-standard-8:pd1"]' ;;
  sev-snp) inventory=inventory.sandbox-snp-gcp${site:+-$site}.yml
    env_name=sandbox-gcp-snp${site:+-$site} default_rows='["4=n2d-standard-4", "32=n2d-standard-32"]' ;;
  *) usage ;;
esac
rows=${rows:-$default_rows}
for file in "$python_archive" "$firmware_index" "$reference_build" "${overlays[@]}"; do
  [ -f "$file" ] || { echo "missing input: $file" >&2; exit 1; }
done
archive=$(realpath "$python_archive") index=$(realpath "$firmware_index")
reference=$(cat -- "$reference_build")
# A site build's staged inputs are data held to their forms: no input can add an ansible variable
# or override one its inventory commits. The reference file holds the uefi_sha384 and at most one
# newline, byte for byte.
if [ -n "$site" ]; then
  for path in "$archive" "$index"; do
    [[ $path =~ $SITE_PATH ]] || {
      echo "--site $site: the staged input $path is not an absolute path of [A-Za-z0-9._/+-]" >&2
      exit 1
    }
  done
  { [[ $reference =~ $UEFI_SHA384 ]] && { printf '%s\n' "$reference" | cmp -s - "$reference_build" \
      || printf '%s' "$reference" | cmp -s - "$reference_build"; }; } || {
    echo "--site $site: $reference_build is not one reference build (96 lowercase hex)" >&2
    exit 1
  }
fi
[ -f "$source_dir/ansible/guest/$inventory" ] || { echo "not a chutes-vm-images checkout: $source_dir" >&2; exit 1; }
# A site inventory whose identity commit has not landed (a value still the pending marker, on any
# line that is not a comment) is never built.
if [ -n "$site" ] && awk -v marker="$PENDING_IDENTITY" \
  '!/^[[:space:]]*#/ && index($0, marker) { found = 1 } END { exit !found }' \
  "$source_dir/ansible/guest/$inventory"; then
  echo "$inventory still carries $PENDING_IDENTITY: its identity commit has not landed" >&2
  exit 1
fi
[ ! -e "$out" ] || { echo "$out exists: outputs are written once" >&2; exit 1; }
[ -z "$(git -C "$source_dir" status --porcelain --untracked-files=all)" ] \
  || { echo "$source_dir is not clean" >&2; exit 1; }
[ ! -e "$source_dir/out/image/$env_name" ] \
  || { echo "$source_dir/out/image/$env_name exists" >&2; exit 1; }

command=(timeout --signal=TERM --kill-after=10m "$limit"
  ansible-playbook -i "$inventory" playbooks/cpu-tee-vm.yml -e auto_approve=true)
for overlay in "${overlays[@]}"; do command+=(-e "@$(realpath "$overlay")"); done
for pair in "${extra_vars[@]}"; do command+=(-e "$pair"); done
if [ -n "$site" ]; then
  # Each staged input one JSON object (ansible loads an argument that starts with "{" as data,
  # never as key=value pairs); the prediction rows are the site inventory's own.
  command+=(
    -e "{\"guest_python_archive_src\": \"$archive\"}"
    -e "{\"gce_firmware_index_path\": \"$index\"}"
    -e "{\"gcp_reference_build\": \"$reference\"}"
  )
else
  command+=(
    -e "guest_python_archive_src=$archive"
    -e "gce_firmware_index_path=$index"
    -e "gcp_reference_build=$reference"
    -e "{\"gcp_prediction_rows\": $rows}"
  )
fi
if $dry_run; then
  printf '%s\n' "${command[@]}"
  exit 0
fi

mkdir -p "$(dirname "$out")"
log=$(dirname "$out")/$(basename "$out").build.log
export PYTHONDONTWRITEBYTECODE=1 NO_CACHE=true USER=root
TMPDIR=$(mktemp -d "$(dirname "$out")/tmp.XXXXXX"); export TMPDIR
unset SOURCE_DATE_EPOCH                          # the committed epoch governs
(cd "$source_dir/ansible/guest" && "${command[@]}") > "$log" 2>&1
mv "$source_dir/out/image/$env_name" "$out"   # outputs outside the checkout
[ -z "$(git -C "$source_dir" status --porcelain --untracked-files=all)" ] \
  || { echo "the build left changes in $source_dir" >&2; exit 1; }

# The exported dbx must be the sealed root's. The outputs also hold the prepare phase's
# checkpoint <version>-prepared.qcow2 beside the final image; only the final image is sealed.
images=()
for image in "$out"/*.qcow2; do
  case "$image" in *-prepared.qcow2) ;; *) [ -f "$image" ] && images+=("$image") ;; esac
done
[ "${#images[@]}" -eq 1 ] || { echo "expected one final qcow2 in $out" >&2; exit 1; }
root=$(guestfish --ro -a "${images[0]}" run : findfs-label chutes-root)
guestfish --ro -a "${images[0]}" run : mount-options ro,norecovery "$root" / \
  : download /usr/share/secureboot/updates/dbx/dbxupdate_x64.bin "$out/dbxupdate_x64.root.bin"
cmp "$out/dbxupdate_x64.bin" "$out/dbxupdate_x64.root.bin"
(cd "$out" && sha256sum -- * > SHA256SUMS.outputs)
echo "built $(git -C "$source_dir" rev-parse HEAD) into $out"
