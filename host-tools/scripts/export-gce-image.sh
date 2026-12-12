#!/usr/bin/env bash
#
# export-gce-image.sh: convert a qcow2 guest image into a Google Compute Engine image tarball (one
# raw disk named exactly "disk.raw") for an Intel TDX or AMD SEV-SNP Confidential VM.
#
# The gzip stream comes from pigz with -n (no name, MTIME 0) and fixed 128 KiB blocks, so two
# exports of one qcow2 are byte-equal for one pigz version (the packaging line prints it).
#
# Usage:
#   export-gce-image.sh --tee-type tdx|sev-snp [--raw <dir>/disk.raw] <input.qcow2> [output_dir]
#
# --raw: tar an existing raw conversion instead of converting again. It must be a regular file
# named disk.raw whose content `qemu-img compare` finds equal to the qcow2's; it is rounded up to a
# whole GiB in place and deleted once the archive is published.
#
# Requires, beside <input.qcow2>: dbxupdate_x64.bin (the sealed root's signed dbx update, exported
# by the build's GCP prepare phase) and <name>.gcp-prediction.json. Produces
# <output_dir>/<name>-gce.tar.gz and, beside it, <name>.dbxupdate_x64.bin and its .sha256, which
# the printed images create line registers as the dbx initial state (--forbidden-database-file).
# The update must be an authenticated variable whose digests the prediction names: a bare
# signature list stops the Confidential VM before its firmware runs.
set -euo pipefail
# Canonical shared epoch; callers may supply another frozen release epoch explicitly.
if [[ -z "${SOURCE_DATE_EPOCH:-}" ]]; then
  _epoch_defaults="$(dirname "$0")/../../ansible/guest/roles/dm-verity/defaults/main.yml"
  SOURCE_DATE_EPOCH="$(awk '/^verity_source_date_epoch:/{print $2}' "$_epoch_defaults")"
fi
[[ "$SOURCE_DATE_EPOCH" =~ ^[0-9]+$ ]] || { echo "invalid SOURCE_DATE_EPOCH" >&2; exit 1; }
export SOURCE_DATE_EPOCH

usage() {
  echo "usage: export-gce-image.sh --tee-type tdx|sev-snp [--raw <dir>/disk.raw] <input.qcow2> [output_dir]" >&2
  exit 2
}

# The printed next steps are pasted into a shell, so each path is printed as one single-quoted
# word; a path with a control character is refused before anything is written.
shell_quote() {
  local value="$1" escaped="'\\''"
  printf "'%s'" "${value//\'/"$escaped"}"
}
refuse_control_characters() {
  [[ "$1" != *[[:cntrl:]]* ]] || {
    printf 'refusing a path with a control character: %q\n' "$1" >&2
    exit 1
  }
}
# A published companion file never replaces a different file of the same name, and never sits
# behind a symlink.
refuse_other_file_at() {
  local dest="$1" expected="$2"
  if [[ -L "$dest" ]] || { [[ -e "$dest" ]] && { [[ ! -f "$dest" ]] || ! cmp -s -- "$expected" "$dest"; }; }; then
    echo "refusing to overwrite a different file: $dest" >&2
    exit 1
  fi
}

[[ "${1:-}" == "--tee-type" && $# -ge 3 ]] || usage
TEE_TYPE="$2"
shift 2
[[ "$TEE_TYPE" == "tdx" || "$TEE_TYPE" == "sev-snp" ]] || usage
RAW=""
if [[ "${1:-}" == "--raw" ]]; then
  [[ $# -ge 3 ]] || usage
  RAW="$2"
  shift 2
fi
[[ $# -ge 1 && $# -le 2 ]] || usage

SRC="$1"
OUT="${2:-$(dirname "$SRC")}"
refuse_control_characters "$SRC"
refuse_control_characters "$OUT"
[[ -f "$SRC" && ! -L "$SRC" && "$SRC" == *.qcow2 ]] || {
  echo "input must be a regular non-symlink .qcow2 file: $SRC" >&2
  exit 1
}
if [[ -n "$RAW" ]]; then
  refuse_control_characters "$RAW"
  [[ "$(basename -- "$RAW")" == "disk.raw" ]] || {
    echo "refusing a --raw disk not named disk.raw (the archive's one member is the raw's own name): $RAW" >&2
    exit 1
  }
  [[ -f "$RAW" && ! -L "$RAW" ]] || {
    echo "--raw must be a regular non-symlink file: $RAW" >&2
    exit 1
  }
fi
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
refuse_control_characters "$OUT"
name="$(basename "${SRC%.qcow2}")"
tarball="${OUT}/${name}-gce.tar.gz"
[[ ! -e "$tarball" && ! -L "$tarball" ]] || {
  echo "refusing to overwrite existing GCE archive: $tarball" >&2
  exit 1
}

# The signed dbx update and the prediction that names it are required before any conversion.
update="$(dirname -- "$SRC")/dbxupdate_x64.bin"
prediction="${SRC%.qcow2}.gcp-prediction.json"
dbx_out="${OUT}/${name}.dbxupdate_x64.bin"
for file in "$update" "$prediction"; do
  [[ -f "$file" && ! -L "$file" ]] || {
    echo "refusing a GCP image without its signed dbx update and its prediction beside it: $file (regular non-symlink files; the build's GCP prepare phase writes both)" >&2
    exit 1
  }
done
# gcloud reads --forbidden-database-file as a comma-separated list of files.
[[ "$dbx_out" != *,* ]] || {
  echo "refusing an output path with a comma (gcloud splits --forbidden-database-file at commas): $dbx_out" >&2
  exit 1
}
scripts_dir="$(dirname -- "$0")/../../guest-tools/scripts"
[[ -f "${scripts_dir}/gcp_prediction.py" ]] || {
  echo "gcp_prediction.py not found beside this checkout (${scripts_dir}): the dbx update cannot be checked" >&2
  exit 1
}
command -v python3 >/dev/null || {
  echo "python3 not found (it checks the dbx update)" >&2
  exit 1
}

if [[ "$TEE_TYPE" == "tdx" ]]; then
  guest_feature="TDX_CAPABLE"
  confidential_type="TDX"
  machine_type="c3-standard-4"
  cpu_platform_arg=""
  secure_boot_arg=""
else
  guest_feature="SEV_SNP_CAPABLE"
  confidential_type="SEV_SNP"
  machine_type="n2d-standard-2"
  cpu_platform_arg="--min-cpu-platform='AMD Milan'"
  # GCP SEV-SNP image identity pins vTPM PCR7 (Secure Boot state) with PCR4/PCR8/PCR9; the
  # capture tool refuses a Secure-Boot-off instance unless --allow-secure-boot-off is passed.
  secure_boot_arg=" --shielded-secure-boot"
fi

command -v qemu-img >/dev/null || {
  echo "qemu-img not found (install qemu-utils)" >&2
  exit 1
}
command -v pigz >/dev/null || {
  echo "pigz not found (install pigz; it writes the archive's gzip stream)" >&2
  exit 1
}

workdir="$(mktemp -d "${OUT}/.${name}-gce.XXXXXX")"
# The raw disk the archive carries: a fresh conversion in the work directory, or --raw's (which
# this script deletes only after publishing the archive).
raw="${RAW:-${workdir}/disk.raw}"
archive_tmp="${workdir}/${name}-gce.tar.gz"
dbx_tmp="${workdir}/dbxupdate_x64.bin"
dbx_sha256_tmp="${workdir}/dbxupdate_x64.bin.sha256"
cleanup() {
  rm -f "${workdir}/disk.raw" "$archive_tmp" "$dbx_tmp" "$dbx_sha256_tmp"
  rmdir "$workdir" 2>/dev/null || true
}
trap cleanup EXIT

# Check a snapshot and publish exactly that snapshot: a well-formed EFI_VARIABLE_AUTHENTICATION_2
# (gcp_prediction.authenticated_update_payload: an EFI_TIME that is a real date and time with zero
# pads, a PKCS#7 WIN_CERTIFICATE_UEFI_GUID whose CertData is within its bound --
# strict DER at every depth and one RFC 2315 SignedData under the UEFI profile, its certificates
# in RFC 5280's template; gcp_prediction.py states the bound and what it leaves
# unchecked, the signature and the chain being the firmware's -- then a signature-list sequence)
# whose sha256 and payload sha256 are the prediction's dbx_update_sha256 and dbx_payload_sha256.
# A bare signature list, a variable outside that bound and an update another prediction names are
# refused.
cp -- "$update" "$dbx_tmp"
dbx_digests="$(python3 -I -B - "$scripts_dir" "$dbx_tmp" "$prediction" <<'PY'
import hashlib
import json
import sys

scripts, update_path, prediction_path = sys.argv[1:4]
sys.path.insert(0, scripts)
import gcp_prediction as model  # noqa: E402

with open(update_path, "rb") as handle:
    update = handle.read()
try:
    payload = model.authenticated_update_payload(update)
except model.PredictionError as exc:
    sys.exit(
        f"refusing the dbx update beside the image: {exc}. The image's dbx initial state is the "
        "signed authenticated variable, as Canonical ships it; a bare signature list stops a "
        "Confidential VM before its firmware runs"
    )
update_sha256 = hashlib.sha256(update).hexdigest()
payload_sha256 = hashlib.sha256(payload).hexdigest()
try:
    with open(prediction_path, "rb") as handle:
        prediction = json.loads(handle.read())
except (OSError, ValueError) as exc:
    sys.exit(f"refusing an unreadable prediction: {exc}")
inputs = prediction.get("inputs") if isinstance(prediction, dict) else None
if (
    not isinstance(inputs, dict)
    or prediction.get("schema") != model.PREDICTION_SCHEMA
):
    sys.exit(f"refusing a prediction that is not a {model.PREDICTION_SCHEMA} document")
if inputs.get("dbx_update_sha256") != update_sha256:
    sys.exit(
        "refusing a dbx update the image's prediction does not name (its dbx_update_sha256 "
        "is another file's)"
    )
if inputs.get("dbx_payload_sha256") != payload_sha256:
    sys.exit(
        "refusing an image whose prediction does not name this update's payload as the dbx "
        "every boot measures (dbx_payload_sha256)"
    )
print(update_sha256, payload_sha256, len(payload))
PY
)" || exit 1
read -r update_sha256 payload_sha256 payload_bytes <<<"$dbx_digests"
printf '%s\n' "$update_sha256" >"$dbx_sha256_tmp"
refuse_other_file_at "$dbx_out" "$dbx_tmp"
refuse_other_file_at "${dbx_out}.sha256" "$dbx_sha256_tmp"

if [[ -n "$RAW" ]]; then
  echo "[1/2] Checking ${RAW} against ${SRC} (qemu-img compare)"
  qemu-img compare -q -f qcow2 -F raw "$SRC" "$raw" || {
    echo "refusing a --raw disk whose content is not the qcow2's (qemu-img compare): $RAW" >&2
    exit 1
  }
else
  echo "[1/2] Converting ${SRC} -> temporary disk.raw (raw)"
  # The full-disk conversion captures every partition, including the dm-verity
  # hash and encrypted scratch partitions.
  qemu-img convert -p -O raw "$SRC" "$raw"
fi

# GCE requires a whole-GiB raw disk. dm-verity conversion can leave a partial
# final GiB, so round the sparse file up without changing embedded partitions.
bytes=$(stat -c%s "$raw")
gb=$(( (bytes + 1073741823) / 1073741824 ))
truncate -s "$((gb * 1073741824))" "$raw"

pigz_threads="$(nproc)"
echo "[2/2] Packaging -> ${tarball} (gzip by $(pigz --version 2>&1): -n -p ${pigz_threads} -b 128 -6)"
( cd "$(dirname -- "$raw")" && tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner --format=oldgnu -Scf - disk.raw | pigz -n -p "$pigz_threads" -b 128 -6 > "$archive_tmp" )
# A same-filesystem hard link is an atomic create-only publication: it fails if
# another process or symlink claimed the final name while conversion was running.
if ! ln -- "$archive_tmp" "$tarball"; then
  echo "refusing to overwrite existing GCE archive: $tarball" >&2
  exit 1
fi
rm -f "$archive_tmp"
[[ -z "$RAW" ]] || rm -f -- "$RAW"
# The update and its .sha256 travel beside the archive, published the same create-only way (a file
# already there passed the identity check above).
publish_checked() {
  local file="$1" dest="$2"
  [[ -e "$dest" || -L "$dest" ]] || ln -- "$file" "$dest" || true
  if [[ ! -f "$dest" || -L "$dest" ]] || ! cmp -s -- "$file" "$dest"; then
    echo "refusing to publish the dbx update beside the archive: $dest is not the checked file" >&2
    exit 1
  fi
}
publish_checked "$dbx_tmp" "$dbx_out"
publish_checked "$dbx_sha256_tmp" "${dbx_out}.sha256"

tarball_word="$(shell_quote "$tarball")"
dbx_word="$(shell_quote "$dbx_out")"
# The object name follows the operator's bucket outside any quote; it stays bare only when it
# needs no quoting.
object_word="$(basename -- "$tarball")"
[[ "$object_word" =~ ^[A-Za-z0-9._+-]+$ ]] || object_word="$(shell_quote "$object_word")"
cat <<EOF

Done: ${tarball}
dbx initial state: ${dbx_out} (sha256 ${update_sha256})
Its payload, the dbx every boot measures: ${payload_bytes} bytes, sha256 ${payload_sha256}
Converted raw-disk size: ${gb} GiB. The imported GCE image's diskSizeGb is authoritative.

Create the image with the build's signed dbx update as its dbx initial state
(--forbidden-database-file below): the sealed root's dbxupdate_x64.bin, a signed authenticated
variable (EFI_VARIABLE_AUTHENTICATION_2), as Canonical ships it with its stock images. The
firmware replaces Google's default dbx with its payload, which every boot of this image, the
first included, measures -- the dbx its prediction names. Never register a bare signature list
(Google's default dbx or a list built from it): one stops the Confidential VM before its
firmware runs. No PK, KEK or db initial state is given (no
--platform-key-file, --key-exchange-key-file or --signature-database-file).

Next steps (run with gcloud configured for your project):

  gcloud storage cp --if-generation-match=0 ${tarball_word} gs://<YOUR_BUCKET>/

  gcloud compute images create <IMAGE_NAME> \
    --source-uri gs://<YOUR_BUCKET>/${object_word} \
    --guest-os-features=UEFI_COMPATIBLE,GVNIC,VIRTIO_SCSI_MULTIQUEUE,${guest_feature} \
    --forbidden-database-file=${dbx_word}

  IMPORTED_DISK_SIZE_GB="\$(gcloud compute images describe <IMAGE_NAME> \
    --format='value(diskSizeGb)')"
  [[ "\${IMPORTED_DISK_SIZE_GB}" =~ ^[1-9][0-9]*$ ]] || {
    echo "imported image did not report a valid diskSizeGb" >&2
    exit 1
  }

Then launch a Confidential VM from it:

  gcloud compute instances create <VM_NAME> \
    --zone=<ZONE> --machine-type=${machine_type} ${cpu_platform_arg} \
    --confidential-compute-type=${confidential_type} --maintenance-policy=TERMINATE${secure_boot_arg} \
    --boot-disk-type=pd-balanced --boot-disk-interface=NVME \
    --boot-disk-size="\${IMPORTED_DISK_SIZE_GB}GB" \
    --image=<IMAGE_NAME>
EOF
