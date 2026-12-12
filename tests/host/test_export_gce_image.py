import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "host-tools/scripts/export-gce-image.sh"
if str(REPO_ROOT / "tests/unit") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests/unit"))
import gcp_dbx_update_testkit as dbx_kit  # noqa: E402

# The sealed root's signed dbx update (the 26.04 snapshot's, byte-identical to Canonical's stock
# images' dbxs): an EFI_VARIABLE_AUTHENTICATION_2.
DBX_UPDATE = REPO_ROOT / "tests/fixtures/gcp_dbx/dbxupdate_x64.bin"
UPDATE_SHA256 = "3e56c3d9e5b12edbd9e4006413d87fba099de1eba33d2bea566e742166cb366a"
# Its payload (EFI_TIME + the WIN_CERTIFICATE stripped by dwLength): one EFI_CERT_SHA256 list of 371
# hashes, the dbx the measured boots recorded on TDX and SEV-SNP.
PAYLOAD_SHA256 = "920e358e0fa61c06d5b713e3e3a709ba994a430c9395d48e2c44010125768784"
PAYLOAD_BYTES = 17836


def _workspace():
    # TMPDIR is honoured (the shared /tmp when it is unset).
    return tempfile.TemporaryDirectory(prefix="gce-export-")


# A GCP image's dbx initial state is the build's signed dbx update (as Canonical's stock images
# carry it); the firmware replaces Google's default dbx with its payload, which every boot measures.
# A bare signature list would stop the Confidential VM before its firmware runs. No PK, KEK or db
# initial state is given.
PK_KEK_DB_FLAGS = (
    "--platform-key-file",
    "--key-exchange-key-file",
    "--signature-database-file",
)
SIGNED_DBX_STATEMENT = (
    "Create the image with the build's signed dbx update as its dbx initial state "
    "(--forbidden-database-file below): the sealed root's dbxupdate_x64.bin, a signed "
    "authenticated variable (EFI_VARIABLE_AUTHENTICATION_2), as Canonical ships it with its stock "
    "images. The firmware replaces Google's default dbx with its payload, which every boot of "
    "this image, the first included, measures -- the dbx its prediction names. Never register a "
    "bare signature list (Google's default dbx or a list built from it): one stops the "
    "Confidential VM before its firmware runs. No PK, KEK or db initial "
    "state is given (no --platform-key-file, --key-exchange-key-file or "
    "--signature-database-file)."
)


def _build_outputs(
    source: Path,
    update: bytes | None = None,
    *,
    update_sha256: str = UPDATE_SHA256,
    payload_sha256: str | None = PAYLOAD_SHA256,
) -> None:
    """What the build's GCP prepare phase leaves beside the qcow2: the sealed root's
    ``dbxupdate_x64.bin`` and the prediction naming it and its payload."""
    (source.parent / "dbxupdate_x64.bin").write_bytes(
        DBX_UPDATE.read_bytes() if update is None else update
    )
    inputs = {"dbx_update_sha256": update_sha256}
    if payload_sha256 is not None:
        inputs["dbx_payload_sha256"] = payload_sha256
    Path(f"{source.with_suffix('')}.gcp-prediction.json").write_text(
        json.dumps({"schema": "chutes.gcp-measurement-prediction.v1", "inputs": inputs})
    )


def _published(name: str) -> list[str]:
    return sorted(
        [
            f"{name}-gce.tar.gz",
            f"{name}.dbxupdate_x64.bin",
            f"{name}.dbxupdate_x64.bin.sha256",
        ]
    )


def _create_block(stdout: str) -> str:
    """The printed ``gcloud compute images create`` command, up to its blank line."""
    return stdout.split("  gcloud compute images create", 1)[1].split("\n\n", 1)[0]


def _fake_qemu(root: Path) -> dict[str, str]:
    bindir = root / "bin"
    bindir.mkdir()
    executable = bindir / "qemu-img"
    executable.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        '[[ "$1" == convert && "$2" == -p && "$3" == -O && "$4" == raw ]]\n'
        'cp --sparse=always "$5" "$6"\n'
        'if [[ -n "${GCE_EXPORT_COLLISION_PATH:-}" ]]; then\n'
        '  printf competitor >"$GCE_EXPORT_COLLISION_PATH"\n'
        "fi\n"
    )
    executable.chmod(0o755)
    return {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}


@pytest.mark.parametrize(
    ("tee_type", "feature", "confidential_type", "machine_type", "cpu_platform"),
    [
        ("tdx", "TDX_CAPABLE", "TDX", "c3-standard-4", None),
        (
            "sev-snp",
            "SEV_SNP_CAPABLE",
            "SEV_SNP",
            "n2d-standard-2",
            "--min-cpu-platform='AMD Milan'",
        ),
    ],
)
def test_export_gce_image_emits_exact_tee_archive_and_create_contract(
    tee_type, feature, confidential_type, machine_type, cpu_platform
):
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.11.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        output = root / "output"
        result = subprocess.run(
            ["bash", str(SCRIPT), "--tee-type", tee_type, str(source), str(output)],
            env=_fake_qemu(root),
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

        # The images create line registers exactly the published update as the dbx initial state,
        # and no PK, KEK or db.
        assert sorted(path.name for path in output.iterdir()) == _published("1.11.0")
        copy = output / "1.11.0.dbxupdate_x64.bin"
        assert copy.read_bytes() == DBX_UPDATE.read_bytes()
        assert (
            output / "1.11.0.dbxupdate_x64.bin.sha256"
        ).read_text() == UPDATE_SHA256 + "\n"
        create = _create_block(result.stdout)
        for flag in PK_KEK_DB_FLAGS:
            assert flag not in create, flag
        assert create.count("--forbidden-database-file") == 1
        # The heredoc joins the printed continuation lines: the create line ends with the flag.
        assert " ".join(create.split()).endswith(
            f"--guest-os-features=UEFI_COMPATIBLE,GVNIC,VIRTIO_SCSI_MULTIQUEUE,{feature} "
            f"--forbidden-database-file='{copy}'"
        )
        assert SIGNED_DBX_STATEMENT in " ".join(result.stdout.split())
        assert f"dbx initial state: {copy} (sha256 {UPDATE_SHA256})" in result.stdout
        assert (
            f"Its payload, the dbx every boot measures: {PAYLOAD_BYTES} bytes, sha256 "
            f"{PAYLOAD_SHA256}" in result.stdout
        )
        assert "dbx seed" not in result.stdout
        assert ".gce-dbx.bin" not in result.stdout

        archive = output / "1.11.0-gce.tar.gz"
        assert archive.is_file()
        with tarfile.open(archive, "r:gz") as bundle:
            assert bundle.getnames() == ["disk.raw"]
            assert bundle.getmember("disk.raw").size == 1024**3
        assert not (output / "disk.raw").exists()
        assert not list(output.glob(".1.11.0-gce.*"))

        assert f"{feature}" in result.stdout
        assert f"--confidential-compute-type={confidential_type}" in result.stdout
        assert f"--machine-type={machine_type}" in result.stdout
        assert "--boot-disk-type=pd-balanced" in result.stdout
        assert "--boot-disk-interface=NVME" in result.stdout
        assert "Converted raw-disk size: 1 GiB" in result.stdout
        assert "gcloud compute images describe <IMAGE_NAME>" in result.stdout
        assert "--format='value(diskSizeGb)'" in result.stdout
        assert '--boot-disk-size="${IMPORTED_DISK_SIZE_GB}GB"' in result.stdout
        assert "--boot-disk-size=100GB" not in result.stdout
        assert "--if-generation-match=0" in result.stdout
        if cpu_platform is None:
            assert "--min-cpu-platform" not in result.stdout
        else:
            assert cpu_platform in result.stdout
        # GCP SEV-SNP pins vTPM PCR7 (Secure Boot state): the launch command enables it.
        if tee_type == "sev-snp":
            assert (
                "--maintenance-policy=TERMINATE --shielded-secure-boot "
                in result.stdout
            )
        else:
            assert "--shielded-secure-boot" not in result.stdout


def test_export_gce_image_reports_rounded_raw_size_without_guessing_imported_size():
    with _workspace() as directory:
        root = Path(directory)
        source = root / "large.qcow2"
        with source.open("wb") as handle:
            handle.truncate(1024**3 + 1)
        _build_outputs(source)
        output = root / "output"

        result = subprocess.run(
            ["bash", str(SCRIPT), "--tee-type", "tdx", str(source), str(output)],
            env=_fake_qemu(root),
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

        with tarfile.open(output / "large-gce.tar.gz", "r:gz") as bundle:
            assert bundle.getmember("disk.raw").size == 2 * 1024**3
        assert "Converted raw-disk size: 2 GiB" in result.stdout
        assert '--boot-disk-size="${IMPORTED_DISK_SIZE_GB}GB"' in result.stdout


def test_export_gce_image_rejects_unknown_tee_and_archive_overwrite():
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.11.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        output = root / "output"
        environment = _fake_qemu(root)

        invalid = subprocess.run(
            ["bash", str(SCRIPT), "--tee-type", "sev", str(source), str(output)],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert invalid.returncode == 2
        assert "tdx|sev-snp" in invalid.stderr

        subprocess.run(
            ["bash", str(SCRIPT), "--tee-type", "tdx", str(source), str(output)],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        repeated = subprocess.run(
            ["bash", str(SCRIPT), "--tee-type", "tdx", str(source), str(output)],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert repeated.returncode == 1
        assert "refusing to overwrite" in repeated.stderr


def test_export_gce_image_does_not_replace_name_claimed_during_conversion():
    with _workspace() as directory:
        root = Path(directory)
        source = root / "race.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        output = root / "output"
        output.mkdir()
        archive = output / "race-gce.tar.gz"
        environment = {
            **_fake_qemu(root),
            "GCE_EXPORT_COLLISION_PATH": str(archive),
        }

        result = subprocess.run(
            ["bash", str(SCRIPT), "--tee-type", "tdx", str(source), str(output)],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )

        assert result.returncode == 1
        assert "refusing to overwrite" in result.stderr
        assert archive.read_bytes() == b"competitor"
        assert not list(output.glob(".race-gce.*"))
        # Nothing is published beside a refused archive: the dbx update neither.
        assert sorted(path.name for path in output.iterdir()) == ["race-gce.tar.gz"]


def _export(
    root: Path, source: Path, output: Path, tee_type: str = "tdx"
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), "--tee-type", tee_type, str(source), str(output)],
        env=_fake_qemu(root),
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _assert_refused_before_conversion(
    result: subprocess.CompletedProcess, output: Path, message: str
) -> None:
    """Refused (exit 1) before any conversion, and nothing published or left behind."""
    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stderr, result.stderr
    assert "[1/2] Converting" not in result.stdout
    assert "--forbidden-database-file" not in result.stdout
    assert not output.exists() or not [
        path
        for path in output.iterdir()
        if path.name.endswith(("-gce.tar.gz", ".dbxupdate_x64.bin", ".sha256"))
        or path.name.startswith(".")
    ]


def _era_default_dbx() -> bytes:
    """Google's default dbx of the era (11 936 bytes, three X.509 lists and one SHA-256 list): a
    bare signature list, which the exporter refuses.
    """
    era = json.loads(
        (
            REPO_ROOT / "guest-tools/gcp-platform-profiles/eras/gce-2026-10.json"
        ).read_text()
    )
    value = bytes.fromhex(era["dbx"]["value"])
    assert len(value) == 11936
    return value


def _malformed(shape: str) -> bytes:
    """One malformed authenticated variable or bare list, from the committed signed update."""
    update = DBX_UPDATE.read_bytes()
    (length,) = struct.unpack_from("<I", update, 16)
    assert (length, len(update) - 16 - length) == (3318, PAYLOAD_BYTES)
    payload = update[16 + length :]

    def with_byte(offset: int, value: int) -> bytes:
        return update[:offset] + bytes([value]) + update[offset + 1 :]

    def with_certificate(certificate: bytes) -> bytes:
        return (
            update[:16]
            + struct.pack("<I", 24 + len(certificate))
            + update[20:40]
            + certificate
            + payload
        )

    certificate = update[40 : 16 + length]
    # Canonical's CertData: a bare DER SignedData (30 82 0c da), whose first field is the
    # version INTEGER 1 (02 01 01).
    assert certificate[:7] == bytes.fromhex("30820cda020101")
    return {
        # A bare EFI_SIGNATURE_LIST sequence: the update's own payload, and the era's default.
        "bare-payload": payload,
        "bare-era-default": _era_default_dbx(),
        # EFI_VARIABLE_AUTHENTICATION_2 broken one field at a time.
        "no-time": update[16:],
        "revision": with_byte(20, 0x01),
        "certificate-type": update[:22] + b"\x02\x00" + update[24:],
        "certificate-guid": update[:24] + bytes(16) + update[40:],
        "time-pad1": with_byte(7, 1),
        "time-nanosecond": with_byte(8, 1),
        "time-zone": with_byte(12, 1),
        "time-daylight": with_byte(14, 1),
        "time-pad2": with_byte(15, 1),
        "certificate-short": update[:16] + struct.pack("<I", length - 1) + update[20:],
        "certificate-long": update[:16] + struct.pack("<I", length + 28) + update[20:],
        "der-tag": with_byte(40, 0x31),
        "no-payload": update[: 16 + length],
        "payload-truncated": update[:-1],
        "payload-trailing": update + b"\x00",
        "truncated": update[: len(update) // 2],
        "empty": b"",
        # An impossible EFI_TIME, and a CertData that is not a DER PKCS#7 SignedData (its
        # framing or its fields; the profile's other cases below).
        "time-month-255": with_byte(2, 0xFF),
        "time-february-30": update[:2] + b"\x02\x1e" + update[4:],
        "certificate-empty-sequence": with_certificate(b"\x30\x00"),
        "certificate-truncated-der": with_certificate(b"\x30\x01\xff"),
        "certificate-inner-overrun": with_certificate(
            b"\x30\x82\x0c\xd9" + certificate[4:-1]
        ),
        "certificate-version": with_certificate(
            certificate[:6] + b"\x03" + certificate[7:]
        ),
    }[shape]


MALFORMED = (
    "bare-payload",
    "bare-era-default",
    "no-time",
    "revision",
    "certificate-type",
    "certificate-guid",
    "time-pad1",
    "time-nanosecond",
    "time-zone",
    "time-daylight",
    "time-pad2",
    "certificate-short",
    "certificate-long",
    "der-tag",
    "no-payload",
    "payload-truncated",
    "payload-trailing",
    "truncated",
    "empty",
    "time-month-255",
    "time-february-30",
    "certificate-empty-sequence",
    "certificate-truncated-der",
    "certificate-inner-overrun",
    "certificate-version",
)


@pytest.mark.parametrize("shape", MALFORMED)
def test_export_gce_image_refuses_a_bare_list_or_a_malformed_authenticated_variable(
    shape,
):
    """A bare signature list and each malformed EFI_VARIABLE_AUTHENTICATION_2 are refused before
    any conversion, even when the prediction names the file's digests."""
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        update = _malformed(shape)
        _build_outputs(
            source,
            update,
            update_sha256=hashlib.sha256(update).hexdigest(),
            payload_sha256=PAYLOAD_SHA256,
        )
        output = root / "output"
        result = _export(root, source, output)
        _assert_refused_before_conversion(
            result, output, "refusing the dbx update beside the image: dbx update"
        )
        assert "a bare signature list stops a Confidential VM" in result.stderr


@pytest.mark.parametrize("name", dbx_kit.CERTDATA_MUTANTS)
def test_export_gce_image_refuses_a_certdata_outside_the_accepted_profile(name):
    """Each mutant of Canonical's CertData is refused before any conversion or publication,
    although the prediction names its update and payload digests."""
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        update = dbx_kit.mutant_update(name)
        assert update.endswith(dbx_kit.payload())
        _build_outputs(
            source,
            update,
            update_sha256=hashlib.sha256(update).hexdigest(),
            payload_sha256=PAYLOAD_SHA256,
        )
        output = root / "output"
        result = _export(root, source, output)
        _assert_refused_before_conversion(
            result, output, "refusing the dbx update beside the image: dbx update: its "
        )
        assert re.search(dbx_kit.CERTDATA_REFUSALS[name], result.stderr), result.stderr


def test_export_gce_image_publishes_the_signed_data_in_its_content_info():
    """The other UEFI form of the same SignedData (its ContentInfo, id-signedData) is exported
    and published byte for byte, as the bare form is."""
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        wrapped = dbx_kit.content_info_wrapped()
        wrapped_sha256 = hashlib.sha256(wrapped).hexdigest()
        _build_outputs(source, wrapped, update_sha256=wrapped_sha256)
        output = root / "output"
        result = _export(root, source, output)
        assert result.returncode == 0, result.stdout + result.stderr
        assert sorted(path.name for path in output.iterdir()) == _published("1.14.0")
        copy = output / "1.14.0.dbxupdate_x64.bin"
        assert copy.read_bytes() == wrapped
        assert (output / "1.14.0.dbxupdate_x64.bin.sha256").read_text() == (
            wrapped_sha256 + "\n"
        )
        assert (
            _create_block(result.stdout).count(f"--forbidden-database-file='{copy}'")
            == 1
        )
        assert (
            f"Its payload, the dbx every boot measures: {PAYLOAD_BYTES} bytes, sha256 "
            f"{PAYLOAD_SHA256}" in result.stdout
        )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("another-update", "the image's prediction does not name"),
        ("era-dbx-prediction", "does not name this update's payload"),
        ("another-payload", "does not name this update's payload"),
        ("not-a-prediction", "not a chutes.gcp-measurement-prediction.v1 document"),
        ("not-json", "refusing an unreadable prediction"),
    ],
)
def test_export_gce_image_refuses_an_update_its_prediction_does_not_name(case, message):
    """The registered update is the one the prediction was computed from: its sha256 is the
    prediction's dbx_update_sha256 and its payload's the prediction's dbx_payload_sha256 (an
    era-default-dbx prediction names none)."""
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        output = root / "output"
        prediction = Path(f"{source.with_suffix('')}.gcp-prediction.json")
        if case == "another-update":
            _build_outputs(source, update_sha256="0" * 64)
        elif case == "era-dbx-prediction":
            _build_outputs(source, payload_sha256=None)
            document = json.loads(prediction.read_text())
            document["inputs"]["era_dbx_sha256"] = hashlib.sha256(
                _era_default_dbx()
            ).hexdigest()
            prediction.write_text(json.dumps(document))
        elif case == "another-payload":
            _build_outputs(source, payload_sha256="1" * 64)
        elif case == "not-a-prediction":
            _build_outputs(source)
            prediction.write_text(json.dumps([UPDATE_SHA256, PAYLOAD_SHA256]))
        else:
            _build_outputs(source)
            prediction.write_text("{")
        result = _export(root, source, output)
        _assert_refused_before_conversion(result, output, message)


@pytest.mark.parametrize(
    "missing",
    [
        "update",
        "prediction",
        "update-symlink",
        "prediction-symlink",
        "update-directory",
    ],
)
def test_export_gce_image_requires_the_signed_update_and_its_prediction(missing):
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        update = root / "dbxupdate_x64.bin"
        prediction = root / "1.14.0.gcp-prediction.json"
        target = update if missing.startswith("update") else prediction
        if missing.endswith("symlink"):
            elsewhere = root / "elsewhere"
            elsewhere.mkdir()
            moved = elsewhere / target.name
            target.rename(moved)
            target.symlink_to(moved)
        elif missing.endswith("directory"):
            target.unlink()
            target.mkdir()
        else:
            target.unlink()
        output = root / "output"
        result = _export(root, source, output)
        _assert_refused_before_conversion(
            result,
            output,
            "refusing a GCP image without its signed dbx update and its prediction beside it",
        )


@pytest.mark.parametrize(
    "present", ["identical", "different", "symlink", "different-sha256", "directory"]
)
def test_export_gce_image_never_replaces_a_different_dbx_file(present):
    """A file already at the published names is kept only when it is the checked update (and its
    .sha256) byte for byte; anything else there is refused before any conversion."""
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        output = root / "output"
        output.mkdir()
        copy = output / "1.14.0.dbxupdate_x64.bin"
        digest = output / "1.14.0.dbxupdate_x64.bin.sha256"
        if present == "identical":
            copy.write_bytes(DBX_UPDATE.read_bytes())
            digest.write_text(UPDATE_SHA256 + "\n")
        elif present == "different":
            copy.write_bytes(b"another image's dbx update")
        elif present == "symlink":
            copy.symlink_to(DBX_UPDATE)
        elif present == "different-sha256":
            digest.write_text("0" * 64 + "\n")
        else:
            copy.mkdir()
        result = _export(root, source, output)
        if present == "identical":
            assert result.returncode == 0, result.stderr
            assert sorted(path.name for path in output.iterdir()) == _published(
                "1.14.0"
            )
            assert copy.read_bytes() == DBX_UPDATE.read_bytes()
            assert digest.read_text() == UPDATE_SHA256 + "\n"
            return
        assert result.returncode == 1, result.stdout + result.stderr
        assert "refusing to overwrite a different file" in result.stderr
        assert "[1/2] Converting" not in result.stdout
        assert not (output / "1.14.0-gce.tar.gz").exists()
        assert not list(output.glob(".1.14.0-gce.*"))


def test_export_gce_image_refuses_an_output_path_gcloud_would_split():
    """gcloud reads --forbidden-database-file as a comma-separated list, so a published path with a
    comma would register other files: refused before anything is converted."""
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        output = root / "out,put"
        result = _export(root, source, output)
        _assert_refused_before_conversion(
            result, output, "refusing an output path with a comma"
        )


def test_export_gce_image_into_the_source_directory():
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        result = _export(root, source, root)
        assert result.returncode == 0, result.stderr
        assert (root / "1.14.0-gce.tar.gz").is_file()
        # The build's own file stays as it is; the published copy sits beside it.
        assert (root / "dbxupdate_x64.bin").read_bytes() == DBX_UPDATE.read_bytes()
        assert (
            root / "1.14.0.dbxupdate_x64.bin"
        ).read_bytes() == DBX_UPDATE.read_bytes()
        assert (
            f"--forbidden-database-file='{root / '1.14.0.dbxupdate_x64.bin'}'"
            in result.stdout
        )


# The printed next steps are pasted into a shell, so each value built from the operator's paths is
# printed as one shell word; a path with a control character is refused before anything is written.

HOSTILE_NAME = 'it\'s $(touch injected) "q" `touch injected` ;x\\y &|<>* ~'
HOSTILE_DIRECTORY = "out 'dir' $(touch injected) ;&"


def _fake_gcloud(root: Path) -> tuple[Path, Path]:
    """A ``gcloud`` that only records each invocation's argv (NUL-separated, one file per call,
    numbered in call order)."""
    bindir = root / "gcloud-bin"
    bindir.mkdir()
    calls = root / "gcloud-calls"
    calls.mkdir()
    executable = bindir / "gcloud"
    executable.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'call="$GCLOUD_CALLS/$(find "$GCLOUD_CALLS" -type f | wc -l)"\n'
        'printf "%s\\0" "$@" >"$call"\n'
    )
    executable.chmod(0o755)
    return bindir, calls


def _pasted(stdout: str) -> str:
    """The printed upload and images-create commands as an operator pastes them, with the bucket
    and image placeholders filled in."""
    (upload,) = [
        line.strip()
        for line in stdout.splitlines()
        if line.strip().startswith("gcloud storage cp ")
    ]
    create = stdout.split("  gcloud compute images create", 1)[1].split("\n\n", 1)[0]
    script = f"{upload}\ngcloud compute images create{create}\n"
    return script.replace("<YOUR_BUCKET>", "a-bucket").replace(
        "<IMAGE_NAME>", "an-image"
    )


def _run_pasted(root: Path, script: str) -> list[list[str]]:
    bindir, calls = _fake_gcloud(root)
    paste = root / "paste"
    paste.mkdir()
    subprocess.run(
        ["bash", "-c", script],
        cwd=paste,
        env={
            **os.environ,
            "PATH": f"{bindir}:{os.environ['PATH']}",
            "GCLOUD_CALLS": str(calls),
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    # Nothing a path spelled ran: the paste directory stays empty.
    assert not list(paste.iterdir())
    return [
        (calls / str(number)).read_bytes().decode().split("\0")[:-1]
        for number in range(len(list(calls.iterdir())))
    ]


@pytest.mark.parametrize(
    ("name", "directory_name"),
    [("1.14.0", "output"), (HOSTILE_NAME, HOSTILE_DIRECTORY)],
    ids=["plain", "hostile"],
)
@pytest.mark.parametrize(
    ("tee_type", "feature"), [("tdx", "TDX_CAPABLE"), ("sev-snp", "SEV_SNP_CAPABLE")]
)
def test_export_gce_image_prints_each_path_as_one_shell_word(
    name, directory_name, tee_type, feature
):
    with _workspace() as directory:
        root = Path(directory)
        source = root / f"{name}.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        output = root / directory_name
        result = _export(root, source, output, tee_type)
        assert result.returncode == 0, result.stderr
        archive = output / f"{name}-gce.tar.gz"
        copy = output / f"{name}.dbxupdate_x64.bin"
        assert archive.is_file()
        assert copy.read_bytes() == DBX_UPDATE.read_bytes()
        assert sorted(path.name for path in output.iterdir()) == _published(name)
        assert _run_pasted(root, _pasted(result.stdout)) == [
            [
                "storage",
                "cp",
                "--if-generation-match=0",
                str(archive),
                "gs://a-bucket/",
            ],
            [
                "compute",
                "images",
                "create",
                "an-image",
                "--source-uri",
                f"gs://a-bucket/{archive.name}",
                f"--guest-os-features=UEFI_COMPATIBLE,GVNIC,VIRTIO_SCSI_MULTIQUEUE,{feature}",
                f"--forbidden-database-file={copy}",
            ],
        ]
        if name == "1.14.0":
            # An ordinary name prints with the local paths single-quoted, the object bare.
            assert (
                f"gcloud storage cp --if-generation-match=0 '{archive}' gs://<YOUR_BUCKET>/"
                in result.stdout
            )
            assert "--source-uri gs://<YOUR_BUCKET>/1.14.0-gce.tar.gz " in result.stdout
            # The create line ends with the dbx initial state, the published copy single-quoted.
            assert f"--forbidden-database-file='{copy}'\n\n" in result.stdout
            assert " ".join(_create_block(result.stdout).split()).endswith(
                f"--guest-os-features=UEFI_COMPATIBLE,GVNIC,VIRTIO_SCSI_MULTIQUEUE,{feature} "
                f"--forbidden-database-file='{copy}'"
            )


@pytest.mark.parametrize("character", ["\n", "\x1b", "\x7f"], ids=["LF", "ESC", "DEL"])
@pytest.mark.parametrize("where", ["input", "output"])
def test_export_gce_image_refuses_a_path_with_a_control_character(where, character):
    with _workspace() as directory:
        root = Path(directory)
        name = f"x{character}y" if where == "input" else "1.14.0"
        source = root / f"{name}.qcow2"
        source.write_bytes(b"qcow2 fixture")
        output = root / ("output" if where == "input" else f"out{character}put")
        result = _export(root, source, output)
        assert result.returncode == 1
        assert "refusing a path with a control character" in result.stderr
        assert "[1/2] Converting" not in result.stdout
        assert not output.exists()


# --- --raw: the build's own raw conversion (named disk.raw, equal to the qcow2 under qemu-img
# compare) is tarred and then deleted ---
import build_gate_testkit as gate  # noqa: E402


def _fake_qemu_with_compare(root: Path) -> dict[str, str]:
    """convert as _fake_qemu; compare -q -f qcow2 -F raw is a byte compare of the two files."""
    bindir = root / "bin"
    bindir.mkdir()
    executable = bindir / "qemu-img"
    executable.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'printf "%s\\n" "$*" >> "$(dirname "$0")/calls"\n'
        'if [[ "$1" == compare ]]; then\n'
        '  [[ "$2" == -q && "$3" == -f && "$4" == qcow2 && "$5" == -F && "$6" == raw ]]\n'
        '  cmp -s -- "$7" "$8"\n'
        "  exit $?\n"
        "fi\n"
        '[[ "$1" == convert && "$2" == -p && "$3" == -O && "$4" == raw ]]\n'
        'cp --sparse=always "$5" "$6"\n'
    )
    executable.chmod(0o755)
    return {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}


def _raw_export(root, source, output, raw, tee_type="tdx", environment=None):
    return subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--tee-type",
            tee_type,
            "--raw",
            str(raw),
            str(source),
            str(output),
        ],
        env=environment or _fake_qemu_with_compare(root),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _raw_beside(source: Path, directory: Path, name: str = "disk.raw") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / name
    raw.write_bytes(source.read_bytes())
    raw.chmod(source.stat().st_mode & 0o777)
    return raw


def test_export_gce_image_raw_mode_publishes_the_default_paths_archive_and_deletes_the_raw():
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.11.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        environment = _fake_qemu_with_compare(root)
        default = subprocess.run(
            ["bash", str(SCRIPT), "--tee-type", "tdx", str(source), str(root / "a")],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        raw = _raw_beside(source, root / "elsewhere" / "1.11.0.gce-raw")
        result = _raw_export(root, source, root / "b", raw, environment=environment)
        assert result.returncode == 0, result.stderr
        assert (
            "[1/2] Checking" in result.stdout
            and "[1/2] Converting" not in result.stdout
        )
        calls = (root / "bin/calls").read_text().splitlines()
        assert calls[-1] == f"compare -q -f qcow2 -F raw {source} {raw}"
        assert sorted(path.name for path in (root / "b").iterdir()) == _published(
            "1.11.0"
        )
        archive = root / "b/1.11.0-gce.tar.gz"
        with tarfile.open(archive, "r:gz") as bundle:
            assert bundle.getnames() == ["disk.raw"]
            assert bundle.getmember("disk.raw").size == 1024**3
            member = bundle.extractfile("disk.raw").read(64)
        assert member == b"qcow2 fixture" + bytes(64 - len(b"qcow2 fixture"))
        # The same archive as the default path's conversion, byte for byte; the raw is gone and
        # its directory left to the caller.
        assert archive.read_bytes() == (root / "a/1.11.0-gce.tar.gz").read_bytes()
        assert not raw.exists() and raw.parent.is_dir()
        assert result.stdout.replace(
            str(root / "b"), "<OUT>"
        ) == default.stdout.replace(str(root / "a"), "<OUT>").replace(
            f"[1/2] Converting {source} -> temporary disk.raw (raw)",
            f"[1/2] Checking {raw} against {source} (qemu-img compare)",
        )


@pytest.mark.parametrize("name", ["other.raw", "disk.raw.tmp", "disk.img"])
def test_export_gce_image_raw_mode_refuses_a_raw_not_named_disk_raw(name):
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.11.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        raw = _raw_beside(source, root / "elsewhere", name)
        result = _raw_export(root, source, root / "output", raw)
        assert result.returncode == 1
        assert "refusing a --raw disk not named disk.raw" in result.stderr
        assert not (root / "output").exists()
        assert raw.read_bytes() == b"qcow2 fixture"


def test_export_gce_image_raw_mode_refuses_a_raw_the_qcow2_does_not_match():
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.11.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        raw = _raw_beside(source, root / "elsewhere")
        raw.write_bytes(b"qcow2 fixturX")
        output = root / "output"
        result = _raw_export(root, source, output, raw)
        assert result.returncode == 1
        assert (
            "refusing a --raw disk whose content is not the qcow2's (qemu-img compare)"
            in result.stderr
        )
        # Nothing published, no work directory left; the refused raw is kept for diagnosis.
        assert list(output.iterdir()) == []
        assert raw.read_bytes() == b"qcow2 fixturX"


@pytest.mark.parametrize("shape", ["missing", "symlink", "directory"])
def test_export_gce_image_raw_mode_requires_a_regular_raw_file(shape):
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.11.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        raw = root / "elsewhere" / "disk.raw"
        raw.parent.mkdir()
        if shape == "symlink":
            raw.symlink_to(_raw_beside(source, root / "real"))
        elif shape == "directory":
            raw.mkdir()
        result = _raw_export(root, source, root / "output", raw)
        assert result.returncode == 1
        assert "--raw must be a regular non-symlink file" in result.stderr
        assert not (root / "output").exists()


def test_export_gce_image_raw_mode_usage():
    with _workspace() as directory:
        root = Path(directory)
        result = subprocess.run(
            ["bash", str(SCRIPT), "--tee-type", "tdx", "--raw", str(root / "disk.raw")],
            env=_fake_qemu_with_compare(root),
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 2
        assert "[--raw <dir>/disk.raw]" in result.stderr


def _real_qcow2(root: Path) -> Path:
    """A 64 MiB qcow2 with data, written zeros and holes, made with the real qemu-img."""
    plain = root / "plain.img"
    with plain.open("wb") as handle:
        handle.truncate(64 * 1024 * 1024)
        handle.seek(1024 * 1024)
        handle.write(os.urandom(3 * 1024 * 1024))
        handle.seek(9 * 1024 * 1024)
        handle.write(bytes(2 * 1024 * 1024))
        handle.seek(40 * 1024 * 1024 + 512)
        handle.write(b"tail data")
    source = root / "1.14.0.qcow2"
    subprocess.run(
        ["qemu-img", "convert", "-f", "raw", "-O", "qcow2", str(plain), str(source)],
        check=True,
        capture_output=True,
    )
    _build_outputs(source)
    return source


def _real_raw(source: Path, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "disk.raw"
    subprocess.run(
        ["qemu-img", "convert", "-O", "raw", str(source), str(raw)],
        check=True,
        capture_output=True,
    )
    return raw


def _extract(archive: Path, directory: Path) -> Path:
    directory.mkdir()
    subprocess.run(
        ["tar", "-xzSf", str(archive), "-C", str(directory)],
        check=True,
        capture_output=True,
    )
    assert sorted(path.name for path in directory.iterdir()) == ["disk.raw"]
    return directory / "disk.raw"


def test_export_gce_image_raw_mode_with_the_real_tools(tmp_path):
    """Real qemu-img, tar, pigz and gzip: an archive from a kept raw (on the output's filesystem or
    another) holds the qcow2's content, and a raw with one changed byte is refused."""
    gate.require_tools("qemu-img", "tar", "gzip", "pigz", "cmp")
    environment = dict(os.environ)
    source = _real_qcow2(tmp_path)
    default = subprocess.run(
        ["bash", str(SCRIPT), "--tee-type", "tdx", str(source), str(tmp_path / "a")],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert "[1/2] Converting" in default.stdout
    raw = _real_raw(source, tmp_path / "kept.gce-raw")
    same_fs = _raw_export(
        tmp_path, source, tmp_path / "b", raw, environment=environment
    )
    assert same_fs.returncode == 0, same_fs.stderr
    assert not raw.exists()
    archive = tmp_path / "b/1.14.0-gce.tar.gz"
    assert archive.read_bytes() == (tmp_path / "a/1.14.0-gce.tar.gz").read_bytes()
    with gate.second_filesystem(tmp_path) as other:
        assert os.stat(other).st_dev != os.stat(tmp_path).st_dev
        raw = _real_raw(source, other / "1.14.0.gce-raw")
        result = _raw_export(
            tmp_path, source, tmp_path / "c", raw, environment=environment
        )
        assert result.returncode == 0, result.stderr
        assert not raw.exists()
        with tarfile.open(tmp_path / "c/1.14.0-gce.tar.gz", "r:gz") as bundle:
            assert bundle.getnames() == ["disk.raw"]
            assert bundle.getmember("disk.raw").size == 1024**3
        extracted = _extract(tmp_path / "c/1.14.0-gce.tar.gz", tmp_path / "x")
        subprocess.run(
            [
                "qemu-img",
                "compare",
                "-q",
                "-f",
                "qcow2",
                "-F",
                "raw",
                str(source),
                str(extracted),
            ],
            check=True,
        )
        bad = _real_raw(source, other / "bad.gce-raw")
        with bad.open("r+b") as handle:
            handle.seek(1024 * 1024 + 17)
            byte = handle.read(1)
            handle.seek(1024 * 1024 + 17)
            handle.write(bytes([byte[0] ^ 0x01]))
        refused = _raw_export(
            tmp_path, source, tmp_path / "d", bad, environment=environment
        )
        assert refused.returncode == 1
        assert "content is not the qcow2's (qemu-img compare)" in refused.stderr
        assert list((tmp_path / "d").iterdir()) == []


# --- The archive's gzip stream is written by `pigz -n -p "$(nproc)" -b 128 -6`,
# required like qemu-img. -n stores no file name and MTIME 0; with fixed 128 KiB blocks the output
# does not depend on the thread count, so two exports of one qcow2 are byte-equal. ---------------
GZIP_FEXTRA, GZIP_FNAME, GZIP_FCOMMENT = 0x04, 0x08, 0x10
MIB = 1024 * 1024


def _recording_pigz(root: Path) -> tuple[Path, Path]:
    """A ``pigz`` first on PATH that appends its arguments (one line per call) and runs the real
    pigz."""
    real = shutil.which("pigz")
    assert real, "export-gce-image.sh requires pigz"
    bindir = root / "pigz-bin"
    bindir.mkdir()
    calls = root / "pigz-calls"
    wrapper = bindir / "pigz"
    wrapper.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'printf "%s\\n" "$*" >> {shlex.quote(str(calls))}\n'
        f'exec {shlex.quote(real)} "$@"\n'
    )
    wrapper.chmod(0o755)
    return bindir, calls


def _compressions(calls: Path, seen: int = 0) -> list[str]:
    """The recorded pigz calls after the first ``seen`` lines, without the version query."""
    lines = calls.read_text().splitlines() if calls.exists() else []
    return [line for line in lines[seen:] if line != "--version"]


def _nproc(environment: dict[str, str]) -> str:
    return subprocess.run(
        ["nproc"], env=environment, check=True, capture_output=True, text=True
    ).stdout.strip()


def _gzip_header(archive: Path) -> tuple[int, int]:
    """(FLG, MTIME) of the archive's gzip header (RFC 1952), after checking ID1 ID2 CM."""
    head = archive.read_bytes()[:10]
    assert head[:3] == b"\x1f\x8b\x08", head
    return head[3], struct.unpack("<I", head[4:8])[0]


def test_export_gce_image_compresses_with_pigz_and_prints_its_version_and_flags():
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        environment = _fake_qemu(root)
        bindir, calls = _recording_pigz(root)
        environment["PATH"] = f"{bindir}:{environment['PATH']}"
        for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT"):
            environment.pop(name, None)
        version = subprocess.run(
            [shutil.which("pigz"), "--version"], capture_output=True, text=True
        )
        version = (version.stdout + version.stderr).strip()
        assert version.startswith("pigz ")
        archives = []
        for label, threads in (("default", None), ("p2", "2"), ("p16", "16")):
            run_environment = dict(environment)
            if threads is not None:
                run_environment["OMP_NUM_THREADS"] = threads
            expected = _nproc(run_environment)
            assert threads is None or expected == threads
            seen = len(calls.read_text().splitlines()) if calls.exists() else 0
            output = root / label
            result = subprocess.run(
                ["bash", str(SCRIPT), "--tee-type", "tdx", str(source), str(output)],
                env=run_environment,
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert result.returncode == 0, result.stderr
            # One compression, with exactly the documented flags and nproc's thread count.
            assert _compressions(calls, seen) == [f"-n -p {expected} -b 128 -6"]
            archive = output / "1.14.0-gce.tar.gz"
            assert (
                f"[2/2] Packaging -> {archive} (gzip by {version}: -n -p {expected} -b 128 -6)"
                in result.stdout.splitlines()
            )
            flags, mtime = _gzip_header(archive)
            assert flags & GZIP_FNAME == 0 and mtime == 0
            archives.append(archive.read_bytes())
        assert archives[0] == archives[1] == archives[2]


def _path_without(tool: str, root: Path, search_path: str) -> str:
    """A one-directory PATH holding links to every executable on ``search_path`` but ``tool``."""
    bindir = root / f"without-{tool}"
    bindir.mkdir()
    for directory in search_path.split(os.pathsep):
        if not directory or not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            target = os.path.join(directory, name)
            link = bindir / name
            if name == tool or link.exists() or link.is_symlink():
                continue
            if os.path.isfile(target) and os.access(target, os.X_OK):
                link.symlink_to(target)
    assert not (bindir / tool).exists()
    return str(bindir)


def test_export_gce_image_refuses_without_pigz_before_converting():
    with _workspace() as directory:
        root = Path(directory)
        source = root / "1.14.0.qcow2"
        source.write_bytes(b"qcow2 fixture")
        _build_outputs(source)
        environment = _fake_qemu(root)
        environment["PATH"] = _path_without("pigz", root, environment["PATH"])
        output = root / "output"
        result = subprocess.run(
            ["bash", str(SCRIPT), "--tee-type", "tdx", str(source), str(output)],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 1, result.stdout + result.stderr
        assert "pigz not found" in result.stderr
        assert "[1/2]" not in result.stdout
        assert list(output.iterdir()) == []


def _real_mixed_qcow2(root: Path) -> Path:
    """A 128 MiB qcow2 whose tar stream spans many 128 KiB pigz blocks: random and repetitive
    data, written zeros and holes, made with the real qemu-img."""
    plain = root / "mixed.img"
    line = b"pigz output does not depend on the thread count\n"
    with plain.open("wb") as handle:
        handle.truncate(128 * MIB)
        handle.seek(1 * MIB)
        handle.write(os.urandom(12 * MIB))
        handle.seek(20 * MIB)
        handle.write(line * (8 * MIB // len(line)))
        handle.seek(40 * MIB)
        handle.write(bytes(4 * MIB))
        handle.seek(100 * MIB + 512)
        handle.write(b"tail data")
    source = root / "1.14.0.qcow2"
    subprocess.run(
        ["qemu-img", "convert", "-f", "raw", "-O", "qcow2", str(plain), str(source)],
        check=True,
        capture_output=True,
    )
    _build_outputs(source)
    return source


def test_export_gce_image_pigz_archives_are_byte_equal_across_runs_and_thread_counts(
    tmp_path,
):
    """Real qemu-img, tar and pigz: two exports of one qcow2, and exports with -p 2 and -p 16,
    give the same archive bytes."""
    gate.require_tools("qemu-img", "tar", "pigz", "nproc", "cmp")
    source = _real_mixed_qcow2(tmp_path)
    bindir, calls = _recording_pigz(tmp_path)
    environment = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT"):
        environment.pop(name, None)
    archives = {}
    for label, threads in (
        ("first", None),
        ("second", None),
        ("p2", "2"),
        ("p16", "16"),
    ):
        run_environment = dict(environment)
        if threads is not None:
            run_environment["OMP_NUM_THREADS"] = threads
        expected = _nproc(run_environment)
        assert threads is None or expected == threads
        seen = len(calls.read_text().splitlines()) if calls.exists() else 0
        result = subprocess.run(
            [
                "bash",
                str(SCRIPT),
                "--tee-type",
                "tdx",
                str(source),
                str(tmp_path / label),
            ],
            env=run_environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert result.returncode == 0, result.stderr
        assert _compressions(calls, seen) == [f"-n -p {expected} -b 128 -6"]
        archives[label] = tmp_path / label / "1.14.0-gce.tar.gz"
    # The stream spans many blocks, so 16 threads really compress in parallel.
    assert archives["first"].stat().st_size > 32 * 128 * 1024
    for label in ("second", "p2", "p16"):
        subprocess.run(
            ["cmp", "--", str(archives["first"]), str(archives[label])], check=True
        )


def test_export_gce_image_pigz_archive_header_member_and_content(tmp_path):
    """Real qemu-img, tar, pigz and gzip: the gzip header has MTIME 0 and no name, and the archive
    holds only disk.raw, which extracts equal to its source."""
    gate.require_tools("qemu-img", "tar", "gzip", "pigz", "cmp")
    source = _real_mixed_qcow2(tmp_path)
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--tee-type",
            "sev-snp",
            str(source),
            str(tmp_path / "out"),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    archive = tmp_path / "out/1.14.0-gce.tar.gz"
    flags, mtime = _gzip_header(archive)
    assert flags & (GZIP_FNAME | GZIP_FCOMMENT | GZIP_FEXTRA) == 0
    assert mtime == 0
    for tester in (["pigz", "-t"], ["gzip", "-t"]):
        subprocess.run([*tester, str(archive)], check=True, capture_output=True)
    with tarfile.open(archive, "r:gz") as bundle:
        assert bundle.getnames() == ["disk.raw"]
        assert bundle.getmember("disk.raw").size == 1024**3
    extracted = _extract(archive, tmp_path / "x")
    subprocess.run(
        [
            "qemu-img",
            "compare",
            "-q",
            "-f",
            "qcow2",
            "-F",
            "raw",
            str(source),
            str(extracted),
        ],
        check=True,
    )
    direct = _real_raw(source, tmp_path / "direct")
    os.truncate(direct, 1024**3)
    subprocess.run(["cmp", "--", str(direct), str(extracted)], check=True)
