"""The GPU guest's measured pre-service boot gate (``chutes_agent.gpu_boot_gate``): it admits only a
signed platform-mode launch on the immutable dm-verity image."""

import base64
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from chutes_agent import gpu_boot_gate
from chutes_agent.gpu_boot_gate import (
    CMDLINE_HARDENING_TOKENS,
    DEBUG_CONSOLE_TOKEN,
    EFI_NORUNTIME_TOKEN,
    KERNEL_LOCK_TOKENS,
    PLATFORM_TABLES_KEY,
    GpuBootGateError,
    enforce_miner_absence,
    measured_kernel_mode,
    parse_kernel_mode,
    sidecar_command_line,
    verify_boot,
    verity_cmdline_tokens,
    write_verified_state,
)
from chutes_agent.gpu_claims import canonical_gpu_claim_bytes, parse_exact_gpu_claims
from chutes_agent.gpu_devices import parse_verified_launch_state
from chutes_agent.gpu_workload_claims import (
    SIGNED_WORKLOAD_CLAIMS_SCHEMA,
    canonical_workload_gpu_claim_bytes,
    parse_exact_workload_gpu_claims,
)
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

MINER_ABSENCE_MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "ansible/guest/roles/gpu-artifact/files/gpu-miner-absence.json"
)

# The fail-closed hardening tokens sit between ``fastboot`` and ``ro`` in every
# measured sidecar.
HARDENING = " ".join(CMDLINE_HARDENING_TOKENS)

# Every GPU platform sidecar carries ``efi=noruntime`` after the mode; an
# SEV-SNP one then exactly one platform-table token. This synthetic token names two
# documented members (SHA-384 of fixed ASCII strings), strictly ascending.
SNP_PLATFORM_TABLES_TOKEN = PLATFORM_TABLES_KEY + ",".join(
    sorted(
        hashlib.sha384(f"synthetic GPU transcript {index}".encode("ascii")).hexdigest()
        for index in range(2)
    )
)


def _platform_sidecar(
    roothash: str,
    *,
    mode: str = "platform",
    platform_tables_token: str | None = None,
    debug_console: bool = False,
    kernel_lock: tuple[str, ...] = (),
) -> str:
    """The measured GPU platform sidecar without its trailing newline."""

    sidecar = (
        "root=/dev/mapper/verity-root "
        f"verity.roothash={roothash} fastboot {HARDENING} ro management_mode={mode} "
        + " ".join((EFI_NORUNTIME_TOKEN, *kernel_lock))
    )
    if platform_tables_token is not None:
        sidecar += f" {platform_tables_token}"
    if debug_console:
        sidecar += f" {DEBUG_CONSOLE_TOKEN}"
    return sidecar


def _write_miner_absence(tmp_path: Path) -> tuple[Path, Path]:
    """The committed measured manifest plus an empty absence root."""

    manifest = tmp_path / "miner-absence.json"
    manifest.write_bytes(MINER_ABSENCE_MANIFEST.read_bytes())
    root = tmp_path / "absence-root"
    root.mkdir(exist_ok=True)
    return manifest, root


def _tdx_device_root(root: Path) -> Path:
    """A guest root exposing exactly the TDX guest device node."""

    device_root = root.parent / "tdx-device-root"
    (device_root / "dev").mkdir(parents=True, exist_ok=True)
    (device_root / "dev/tdx_guest").touch()
    return device_root


def _verify(cmdline, config, public_key, source, absence, now_minute=5):
    manifest, root = absence
    return verify_boot(
        command_line=cmdline,
        config_dir=config,
        public_key_path=public_key,
        source_manifest_path=source,
        miner_absence_path=manifest,
        absence_root=root,
        now=datetime(2026, 7, 23, 0, now_minute, tzinfo=timezone.utc),
        device_root=_tdx_device_root(root),
    )


SERIAL_JOURNAL_DROPIN = (
    "etc/systemd/journald.conf.d/99-zz-chutes-dev-serial-journal.conf"
)


def _diagnostics(
    debug_console: bool,
    serial_journal: bool,
    declared_debug_console: bool | None,
    declared_serial_journal: bool | None,
) -> dict:
    """The measured artifact-source declaration: the build's own switches unless
    a test declares otherwise."""

    return {
        "debug_console": (
            debug_console if declared_debug_console is None else declared_debug_console
        ),
        "serial_journal": (
            serial_journal
            if declared_serial_journal is None
            else declared_serial_journal
        ),
    }


def _write_serial_journal_dropin(absence: tuple[Path, Path]) -> None:
    """A gpu_guest_serial_journal image carries the journald drop-in in its root."""

    _manifest, root = absence
    dropin = root / SERIAL_JOURNAL_DROPIN
    dropin.parent.mkdir(parents=True, exist_ok=True)
    dropin.write_text("[Journal]\nForwardToConsole=yes\n", encoding="ascii")


def _fixture(
    tmp_path: Path,
    *,
    mode: str = "platform",
    debug_console: bool = False,
    serial_journal: bool = False,
    declared_debug_console: bool | None = None,
    declared_serial_journal: bool | None = None,
    platform_tables_token: str | None = None,
):
    claims = json.loads(
        (
            Path(__file__).resolve().parents[1] / "fixtures/gpu_launch_claims_v1.json"
        ).read_text()
    )
    claims["image_version"] = "1.12.0"
    claims["management_mode"] = mode
    claims["measurement_name"] = f"gpu-baremetal-tdx-1.12.0-b200-8gpu-{mode}"
    if mode == "miner":
        for key in (
            "chute_id",
            "job_id",
            "container_repository",
            "container_manifest_digest",
            "descriptor_closure_sha256",
        ):
            claims.pop(key, None)
        claims["allowed_manifests"] = []
        claims["allowed_blobs"] = []
        claims["allowed_manifest_tags"] = []
        claims["manifest_tag_digests"] = {}
        claims["miner_hourly_cost"] = 12.5
    sidecar = _platform_sidecar(
        "7" * 64,
        mode=mode,
        platform_tables_token=platform_tables_token,
        debug_console=debug_console,
    )
    claims["mode_cmdline_sha256"] = hashlib.sha256(
        (sidecar + "\n").encode("ascii")
    ).hexdigest()
    # The guest observes the sidecar behind the firmware-synthesized initrd
    # load option (edk2-stable202605 prefixes it), never the bare sidecar.
    cmdline = f"initrd=initrd {sidecar}"
    parsed = parse_exact_gpu_claims(claims)
    claim_bytes = canonical_gpu_claim_bytes(parsed)
    claims_sha256 = hashlib.sha256(claim_bytes).hexdigest()
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_key = private_key.public_key()
    public_path = tmp_path / "validator.pub"
    public_path.write_bytes(
        public_key.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    key_id = hashlib.sha256(
        public_key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).hexdigest()
    envelope = {
        "schema": "chutes.gpu-signed-launch-claims",
        "version": 1,
        "algorithm": "ES256",
        "key_id": key_id,
        "key_epoch": 1,
        "claims": claims,
        "claims_sha256": claims_sha256,
        "signature": base64.b64encode(
            private_key.sign(claim_bytes, ec.ECDSA(hashes.SHA256()))
        ).decode("ascii"),
    }
    config = tmp_path / "config"
    config.mkdir()
    scalar = {
        "chutes-compute-type": "gpu",
        "chutes-management-mode": mode,
        "chutes-reservation-id": claims["reservation_id"],
        "chutes-reservation-sha256": claims_sha256,
        "chutes-release-target-sha256": claims["release_target_sha256"],
        "chutes-launch-nonce": claims["launch_nonce"],
        "chutes-boot-generation": str(claims["host_boot_generation"]),
        "chutes-launch-profile-id": claims["measurement_name"],
        "chutes-running-image-sha256": claims["image_sha256"],
        "chutes-running-image-version": claims["image_version"],
        "chutes-running-release-id": claims["gpu_release_id"],
        "chutes-process-incarnation": claims["process_incarnation"],
        "chutes-gpu-allocation-group-id": claims["allocation_group_id"],
        "chutes-gpu-allocation-group-generation": str(
            claims["allocation_group_generation"]
        ),
        "chutes-gpu-reservation-generation": str(claims["reservation_generation"]),
        "chutes-assigned-gpu-bdfs": ",".join(claims["gpu_bdfs"]),
        "chutes-assigned-gpu-uuids": ",".join(claims["gpu_uuids"]),
        "chutes-assigned-gpu-identifiers": ",".join(claims["gpu_identifiers"]),
        "chutes-assigned-gpu-attestation-certificate-sha256s": ",".join(
            claims["gpu_attestation_certificate_sha256s"]
        ),
        "chutes-gpu-topology-fingerprint": claims["topology_fingerprint"],
        "chutes-gpu-profile-id": claims["gpu_profile_id"],
        "chutes-gpu-profile-contract-sha256": claims["profile_contract_sha256"],
        "chutes-gpu-release-id": claims["gpu_release_id"],
        "chutes-gpu-qemu-sha256": claims["qemu_binary_sha256"],
        "chutes-gpu-tdvf-sha256": claims["tdvf_sha256"],
        "chutes-gpu-kernel-sha256": claims["kernel_sha256"],
        "chutes-gpu-initrd-sha256": claims["initrd_sha256"],
        "chutes-gpu-mode-cmdline-sha256": claims["mode_cmdline_sha256"],
        "chutes-gpu-host-id": claims["host_id"],
        "chutes-gpu-host-key-generation": str(claims["host_key_generation"]),
        "chutes-gpu-workload-owner": claims["workload_owner"],
        "chutes-gpu-qemu-package-version": claims["qemu_package_version"],
        "chutes-gpu-machine-type": claims["machine_type"],
        "chutes-gpu-kernel-measurement-mode": claims["kernel_measurement_mode"],
        "chutes-gpu-image-sha256": claims["image_sha256"],
        "chutes-gpu-image-version": claims["image_version"],
        "chutes-gpu-allowed-manifests-b64": base64.b64encode(
            json.dumps(
                claims["allowed_manifests"], separators=(",", ":"), sort_keys=True
            ).encode("ascii")
        ).decode("ascii"),
        "chutes-gpu-allowed-blobs-b64": base64.b64encode(
            json.dumps(
                claims["allowed_blobs"], separators=(",", ":"), sort_keys=True
            ).encode("ascii")
        ).decode("ascii"),
        "chutes-gpu-allowed-manifest-tags-b64": base64.b64encode(
            json.dumps(
                claims["allowed_manifest_tags"],
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        ).decode("ascii"),
        "chutes-gpu-manifest-tag-digests-b64": base64.b64encode(
            json.dumps(
                claims["manifest_tag_digests"],
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        ).decode("ascii"),
        "chutes-server-id": claims["server_id"],
    }
    for key in (
        "chute_id",
        "job_id",
        "container_repository",
        "container_manifest_digest",
        "descriptor_closure_sha256",
    ):
        if key in claims:
            scalar[f"chutes-gpu-{key.replace('_', '-')}"] = str(claims[key])
    scalar["chutes-gpu-reservation-claims-b64"] = base64.b64encode(claim_bytes).decode(
        "ascii"
    )
    scalar["chutes-gpu-signed-claims-envelope-b64"] = base64.b64encode(
        json.dumps(
            envelope,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    ).decode("ascii")
    if mode == "miner":
        scalar["chutes-miner-hourly-cost"] = str(claims["miner_hourly_cost"])
    for name, value in scalar.items():
        (config / name).write_text(value, encoding="ascii")
    source = {
        "schema": "chutes.gpu-artifact-source",
        "version": 3,
        "source_identity": "1.12.0",
        "compute_type": "gpu",
        "tee_type": "tdx",
        "boot_mode": "direct",
        "root_mode": "dm-verity",
        "management_modes": ["platform"],
        "profile_contract_sha256": claims["profile_contract_sha256"],
        "source_manifest_sha256": "a" * 64,
        "build_inputs_sha256": "b" * 64,
        "launch_public_key_id": key_id,
        "launch_public_key_epoch": 1,
        # Artifact source v3: the V1 lineage signs
        # neither NVSwitch slots nor the nvle mode, so only a ``none`` record admits it.
        "profiles": {
            claims["gpu_profile_id"]: {
                "status": "active",
                "multi_gpu_mode": "none",
                "nvswitch_count": 0,
                "expected_gpu_identifiers": ["b200"],
            }
        },
        "nvidia_driver_version": "595.112.13",
        "nvidia_container_toolkit_version": "1.19.1-1",
        "diagnostics": _diagnostics(
            debug_console,
            serial_journal,
            declared_debug_console,
            declared_serial_journal,
        ),
    }
    source_path = tmp_path / "source.json"
    source_path.write_text(
        json.dumps(source, separators=(",", ":"), sort_keys=True),
        encoding="ascii",
    )
    absence = _write_miner_absence(tmp_path)
    if serial_journal:
        _write_serial_journal_dropin(absence)
    return claims, cmdline, config, public_path, source_path, absence


def test_signed_gpu_gate_accepts_exact_platform_claim(tmp_path):
    claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)

    mode, envelope, environment = _verify(cmdline, config, public_key, source, absence)

    assert mode == "platform"
    assert envelope["claims"] == claims
    assert environment["CHUTES_MANAGEMENT_MODE"] == "platform"


def test_gpu_gate_hard_rejects_signed_miner_claim(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path, mode="miner"
    )

    with pytest.raises(GpuBootGateError, match="refuses miner management mode"):
        _verify(cmdline, config, public_key, source, absence)


def test_gpu_gate_fails_closed_when_any_miner_unit_file_exists(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    _manifest, root = absence
    unit = root / "etc/systemd/system/k3s.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("[Unit]\n")

    with pytest.raises(GpuBootGateError, match="forbidden miner components"):
        _verify(cmdline, config, public_key, source, absence)


def test_gpu_gate_rejects_dual_mode_artifact_source(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    document = json.loads(source.read_text())
    document["management_modes"] = ["platform", "miner"]
    source.write_text(json.dumps(document, separators=(",", ":"), sort_keys=True))

    with pytest.raises(GpuBootGateError, match="source identity is invalid"):
        _verify(cmdline, config, public_key, source, absence)


def test_gpu_gate_rejects_inactive_measured_profile(tmp_path):
    claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    document = json.loads(source.read_text())
    document["profiles"][claims["gpu_profile_id"]]["status"] = "inactive"
    source.write_text(json.dumps(document, separators=(",", ":"), sort_keys=True))

    with pytest.raises(GpuBootGateError, match="not an active measured"):
        _verify(cmdline, config, public_key, source, absence)


def test_miner_absence_check_reports_every_present_forbidden_path(tmp_path):
    manifest, root = _write_miner_absence(tmp_path)
    enforce_miner_absence(manifest, root=root)

    rancher = root / "etc/rancher"
    rancher.mkdir(parents=True)
    k3s = root / "usr/local/bin/k3s"
    k3s.parent.mkdir(parents=True)
    k3s.write_bytes(b"binary")
    with pytest.raises(GpuBootGateError) as excinfo:
        enforce_miner_absence(manifest, root=root)
    assert "/etc/rancher" in str(excinfo.value)
    assert "/usr/local/bin/k3s" in str(excinfo.value)

    tampered = tmp_path / "tampered-absence.json"
    tampered.write_text(
        json.dumps(
            {"schema": "chutes.gpu-miner-absence", "version": 1, "forbidden_paths": []}
        )
    )
    with pytest.raises(GpuBootGateError, match="paths are invalid"):
        enforce_miner_absence(tampered, root=root)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda cmdline: f"{cmdline} management_mode=miner",
        lambda cmdline: cmdline.replace("management_mode=platform", ""),
        lambda cmdline: cmdline.replace(" ro ", " rw "),
        lambda cmdline: f"{cmdline} console=ttyS0",
    ],
)
def test_gpu_gate_rejects_duplicate_missing_rw_and_unknown_cmdline(tmp_path, mutation):
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    with pytest.raises(GpuBootGateError):
        _verify(mutation(cmdline), config, public_key, source, absence)


def test_gpu_gate_accepts_the_debug_console_token_when_the_sidecar_carries_it(tmp_path):
    # A gpu_debug_console build (a diagnostic switch, false in the GPU inventories) appends
    # exactly one console token to the measured platform sidecar so the guest boot
    # is observable on the host serial log.
    _claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path, debug_console=True
    )
    assert DEBUG_CONSOLE_TOKEN == "console=ttyS0,115200n8"
    assert cmdline.endswith(f" {DEBUG_CONSOLE_TOKEN}")
    _verify(cmdline, config, public_key, source, absence)


def test_gpu_gate_rejects_the_debug_console_token_absent_from_the_signed_sidecar(
    tmp_path,
):
    # The structural check permits the token, but mode_cmdline_sha256 still pins the
    # exact bytes: appending it to a build whose signed sidecar lacks it fails closed.
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    with pytest.raises(GpuBootGateError):
        _verify(f"{cmdline} {DEBUG_CONSOLE_TOKEN}", config, public_key, source, absence)


@pytest.mark.parametrize(
    "mutation",
    [
        # A second extra token, even when the signed sidecar carries the console one.
        lambda cmdline: f"{cmdline} loglevel=7",
        lambda cmdline: f"{cmdline} {DEBUG_CONSOLE_TOKEN}",
        # The console token anywhere but last, or in another spelling.
        lambda cmdline: cmdline.replace(
            f" fastboot {HARDENING} ro management_mode=platform {EFI_NORUNTIME_TOKEN} "
            f"{DEBUG_CONSOLE_TOKEN}",
            f" fastboot {HARDENING} {DEBUG_CONSOLE_TOKEN} ro management_mode=platform "
            f"{EFI_NORUNTIME_TOKEN}",
        ),
        # Nor between the mode and ``efi=noruntime``.
        lambda cmdline: cmdline.replace(
            f" {EFI_NORUNTIME_TOKEN} {DEBUG_CONSOLE_TOKEN}",
            f" {DEBUG_CONSOLE_TOKEN} {EFI_NORUNTIME_TOKEN}",
        ),
        lambda cmdline: cmdline.replace(DEBUG_CONSOLE_TOKEN, "console=ttyS0"),
        lambda cmdline: cmdline.replace(DEBUG_CONSOLE_TOKEN, "console=ttyS1,115200n8"),
    ],
)
def test_gpu_gate_rejects_anything_beyond_the_single_debug_console_token(
    tmp_path, mutation
):
    _claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path, debug_console=True
    )
    mutated = mutation(cmdline)
    assert mutated != cmdline
    with pytest.raises(GpuBootGateError):
        _verify(mutated, config, public_key, source, absence)


def test_cmdline_hardening_tuple_is_the_exact_measured_contract():
    # The tuple is the single source of truth; order is contract.
    assert CMDLINE_HARDENING_TOKENS == (
        "panic=1",
        "systemd.import_credentials=no",
        "systemd.ssh_auto=no",
    )
    assert verity_cmdline_tokens("a" * 64) == [
        "root=/dev/mapper/verity-root",
        f"verity.roothash={'a' * 64}",
        "fastboot",
        "panic=1",
        "systemd.import_credentials=no",
        "systemd.ssh_auto=no",
        "ro",
    ]


def test_gpu_gate_rejects_a_cmdline_without_the_hardening_tokens():
    # A line without the hardening tokens is a contract break: a guest booted
    # without panic=1 / import_credentials=no / ssh_auto=no never verifies.
    unhardened = (
        "initrd=initrd root=/dev/mapper/verity-root "
        f"verity.roothash={'7' * 64} fastboot ro management_mode=platform"
    )
    with pytest.raises(GpuBootGateError, match="immutable GPU dm-verity contract"):
        parse_kernel_mode(unhardened, tee_type="tdx", debug_console=False)
    # The hardened line ends with ``efi=noruntime``.
    hardened = "initrd=initrd " + _platform_sidecar("7" * 64)
    assert hardened.endswith(" ro management_mode=platform efi=noruntime")
    assert parse_kernel_mode(hardened, tee_type="tdx", debug_console=False) == (
        "platform",
        "7" * 64,
    )


def _hardening_mutations():
    cases = []
    for token in CMDLINE_HARDENING_TOKENS:
        key, _, _value = token.partition("=")
        cases.append(
            (f"drop {token}", lambda line, t=token: line.replace(f" {t}", "", 1))
        )
        cases.append(
            (
                f"duplicate {token}",
                lambda line, t=token: line.replace(f" {t}", f" {t} {t}", 1),
            )
        )
        cases.append(
            (
                f"re-value {token}",
                lambda line, t=token, k=key: line.replace(f" {t}", f" {k}=other", 1),
            )
        )
    # Re-ordering: any token moved after ``ro`` or in front of ``fastboot``.
    cases.append(
        (
            "reorder after ro",
            lambda line: line.replace(
                f" fastboot {HARDENING} ro", f" fastboot ro {HARDENING}", 1
            ),
        )
    )
    cases.append(
        (
            "reorder before fastboot",
            lambda line: line.replace(
                f" fastboot {HARDENING} ro", f" {HARDENING} fastboot ro", 1
            ),
        )
    )
    cases.append(
        (
            "reorder within the tuple",
            lambda line: line.replace(
                f" {HARDENING} ",
                " " + " ".join(reversed(CMDLINE_HARDENING_TOKENS)) + " ",
                1,
            ),
        )
    )
    cases.append(("panic=0", lambda line: line.replace(" panic=1 ", " panic=0 ", 1)))
    cases.append(
        (
            "import_credentials=yes",
            lambda line: line.replace(
                " systemd.import_credentials=no ", " systemd.import_credentials=yes ", 1
            ),
        )
    )
    cases.append(
        (
            "ssh_auto=yes",
            lambda line: line.replace(
                " systemd.ssh_auto=no ", " systemd.ssh_auto=yes ", 1
            ),
        )
    )
    return cases


@pytest.mark.parametrize(
    "mutation",
    [case[1] for case in _hardening_mutations()],
    ids=[case[0] for case in _hardening_mutations()],
)
def test_gpu_gate_rejects_every_single_hardening_token_mutation(tmp_path, mutation):
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    mutated = mutation(cmdline)
    assert mutated != cmdline
    with pytest.raises(GpuBootGateError):
        parse_kernel_mode(mutated, tee_type="tdx", debug_console=False)
    with pytest.raises(GpuBootGateError):
        _verify(mutated, config, public_key, source, absence)


@pytest.mark.parametrize(
    "mutation",
    [case[1] for case in _hardening_mutations()],
    ids=[case[0] for case in _hardening_mutations()],
)
def test_workload_gate_rejects_every_single_hardening_token_mutation(
    tmp_path, mutation
):
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(tmp_path)
    mutated = mutation(cmdline)
    assert mutated != cmdline
    with pytest.raises(GpuBootGateError):
        _verify_workload(mutated, config, public_key, source, absence)


def test_gpu_gate_rejects_config_claim_mismatch(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    (config / "chutes-gpu-host-id").write_text("different-host")
    with pytest.raises(GpuBootGateError, match="differs"):
        _verify(cmdline, config, public_key, source, absence)


def test_gpu_gate_rejects_invalid_validator_signature(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    envelope_path = config / "chutes-gpu-signed-claims-envelope-b64"
    envelope = json.loads(base64.b64decode(envelope_path.read_text(), validate=True))
    signature = bytearray(base64.b64decode(envelope["signature"], validate=True))
    signature[-1] ^= 1
    envelope["signature"] = base64.b64encode(signature).decode("ascii")
    envelope_path.write_text(
        base64.b64encode(
            json.dumps(
                envelope,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        ).decode("ascii")
    )

    with pytest.raises(GpuBootGateError, match="signature"):
        _verify(cmdline, config, public_key, source, absence)


def test_gpu_gate_rejects_launch_key_rotation_without_new_artifact(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    document = json.loads(source.read_text())
    document["launch_public_key_id"] = "f" * 64
    source.write_text(json.dumps(document, separators=(",", ":"), sort_keys=True))
    with pytest.raises(GpuBootGateError, match="signer differs"):
        _verify(cmdline, config, public_key, source, absence)


def _workload_fixture(
    tmp_path: Path,
    *,
    image_version: str = "1.12.0",
    owner_vm: bool = False,
    cmdline_newline: bool | None = None,
    roothash: str = "7" * 64,
    claims_update: dict | None = None,
    profile_record: dict | None = None,
    debug_console: bool = False,
    serial_journal: bool = False,
    declared_debug_console: bool | None = None,
    declared_serial_journal: bool | None = None,
    platform_tables_token: str | None = None,
    kernel_lock: tuple[str, ...] = (),
):
    """The committed per-workload claims fixture, re-signed for this gate.

    The boot gate binds the artifact source identity to the signed image version and the measured
    command line, so the claims are adjusted to this test's cmdline/source and re-signed with a
    fresh launch key. ``claims_update`` changes the claims before they are signed;
    ``profile_record`` replaces the measured artifact-source record of the claims' profile (the v3
    record by default); ``platform_tables_token`` is an SEV-SNP sidecar's token.
    """

    claims = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "fixtures/gpu_workload_launch_claims_v1.json"
        ).read_text(encoding="ascii")
    )["claims"]
    if owner_vm:
        claims = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures/gpu_owner_vm_launch_claims_v2.json"
            ).read_text()
        )["claims"]
        claims["platform_image_version"] = image_version
    claims["image_version"] = image_version
    sidecar = _platform_sidecar(
        roothash,
        platform_tables_token=platform_tables_token,
        debug_console=debug_console,
        kernel_lock=kernel_lock,
    )
    # An owner VM's measurement and registration sign the canonical command string
    # without a newline; managed GPU artifacts sign the text sidecar with one.
    if cmdline_newline is None:
        cmdline_newline = not owner_vm
    claims["mode_cmdline_sha256"] = hashlib.sha256(
        (sidecar + ("\n" if cmdline_newline else "")).encode("ascii")
    ).hexdigest()
    # The guest observes the sidecar behind the firmware-synthesized initrd
    # load option (edk2-stable202605 prefixes it), never the bare sidecar.
    cmdline = f"initrd=initrd {sidecar}"
    if owner_vm:
        claims["image_version"] = "tenant-root-7"
        claims["artifact_cmdline_sha256"] = claims["mode_cmdline_sha256"]
    claims.update(claims_update or {})
    claim_bytes = canonical_workload_gpu_claim_bytes(
        parse_exact_workload_gpu_claims(claims)
    )
    claims_sha256 = hashlib.sha256(claim_bytes).hexdigest()
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_key = private_key.public_key()
    public_path = tmp_path / "validator.pub"
    public_path.write_bytes(
        public_key.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    key_id = hashlib.sha256(
        public_key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).hexdigest()
    envelope = {
        "schema": (
            "chutes.gpu-signed-workload-launch-claims.v2"
            if owner_vm
            else SIGNED_WORKLOAD_CLAIMS_SCHEMA
        ),
        "version": 2 if owner_vm else 1,
        "claims": claims,
        "claims_sha256": claims_sha256,
        "signature": base64.b64encode(
            private_key.sign(claim_bytes, ec.ECDSA(hashes.SHA256()))
        ).decode("ascii"),
        "launch_public_key_id": key_id,
        "launch_public_key_epoch": 1,
    }
    identity = claims.get("workload_identity") or {}
    config = tmp_path / "config"
    config.mkdir()
    scalar = {
        "chutes-compute-type": "gpu",
        "chutes-management-mode": "platform",
        "chutes-reservation-id": claims["lease_id"],
        "chutes-reservation-sha256": claims_sha256,
        "chutes-release-target-sha256": claims["release_target_sha256"],
        "chutes-launch-nonce": claims["launch_nonce"],
        "chutes-boot-generation": str(claims["host_boot_generation"]),
        "chutes-launch-profile-id": claims["measurement_name"],
        "chutes-running-image-sha256": claims["image_sha256"],
        "chutes-running-image-version": claims["image_version"],
        "chutes-running-release-id": claims["release_id"],
        "chutes-process-incarnation": claims["process_incarnation"],
        "chutes-gpu-reservation-generation": str(claims["lease_generation"]),
        "chutes-assigned-gpu-bdfs": ",".join(claims["gpu_bdfs"]),
        "chutes-assigned-gpu-uuids": ",".join(claims["gpu_uuids"]),
        "chutes-assigned-gpu-identifiers": ",".join(claims["gpu_identifiers"]),
        "chutes-gpu-topology-fingerprint": claims["topology_fingerprint"],
        "chutes-gpu-profile-id": claims["profile_id"],
        "chutes-gpu-profile-contract-sha256": claims["profile_contract_sha256"],
        "chutes-gpu-release-id": claims["release_id"],
        "chutes-gpu-qemu-sha256": claims["qemu_binary_sha256"],
        "chutes-gpu-tdvf-sha256": claims["tdvf_sha256"],
        "chutes-gpu-kernel-sha256": claims["kernel_sha256"],
        "chutes-gpu-initrd-sha256": claims["initrd_sha256"],
        "chutes-gpu-mode-cmdline-sha256": claims["mode_cmdline_sha256"],
        "chutes-gpu-host-id": claims["host_id"],
        "chutes-gpu-host-key-generation": str(claims["host_key_generation"]),
        "chutes-gpu-workload-owner": identity.get("workload_owner"),
        "chutes-gpu-qemu-package-version": claims["qemu_package_version"],
        "chutes-gpu-machine-type": claims["machine_type"],
        "chutes-gpu-kernel-measurement-mode": claims["kernel_measurement_mode"],
        "chutes-gpu-image-sha256": claims["image_sha256"],
        "chutes-gpu-image-version": claims["image_version"],
        "chutes-gpu-chute-id": identity.get("chute_id"),
        "chutes-gpu-job-id": identity.get("job_id"),
        "chutes-gpu-container-repository": identity.get("container_repository"),
        "chutes-gpu-container-manifest-digest": identity.get(
            "container_manifest_digest"
        ),
        "chutes-gpu-descriptor-closure-sha256": claims.get("descriptor_closure_sha256"),
        "chutes-server-id": claims["server_id"],
        "chutes-gpu-reservation-claims-b64": base64.b64encode(claim_bytes).decode(
            "ascii"
        ),
        "chutes-gpu-signed-claims-envelope-b64": base64.b64encode(
            json.dumps(
                envelope,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        ).decode("ascii"),
    }
    if owner_vm:
        for name in (
            "chutes-gpu-chute-id",
            "chutes-gpu-job-id",
            "chutes-gpu-container-repository",
            "chutes-gpu-container-manifest-digest",
            "chutes-gpu-descriptor-closure-sha256",
        ):
            scalar.pop(name)
        scalar["chutes-gpu-workload-owner"] = claims["workload_owner_user_id"]
    for name, value in scalar.items():
        (config / name).write_text(value, encoding="ascii")
    source = {
        "schema": "chutes.gpu-artifact-source",
        "version": 3,
        "source_identity": image_version,
        "compute_type": "gpu",
        "tee_type": "tdx",
        "boot_mode": "direct",
        "root_mode": "dm-verity",
        "management_modes": ["platform"],
        "profile_contract_sha256": claims["profile_contract_sha256"],
        "source_manifest_sha256": "a" * 64,
        "build_inputs_sha256": "b" * 64,
        "launch_public_key_id": key_id,
        "launch_public_key_epoch": 1,
        "profiles": {
            claims["profile_id"]: profile_record
            or {
                "status": "active",
                "multi_gpu_mode": "none",
                "nvswitch_count": 0,
                "expected_gpu_identifiers": ["rtxpro6000"],
            }
        },
        "nvidia_driver_version": "595.112.13",
        "nvidia_container_toolkit_version": "1.19.1-1",
        "diagnostics": _diagnostics(
            debug_console,
            serial_journal,
            declared_debug_console,
            declared_serial_journal,
        ),
    }
    source_path = tmp_path / "source.json"
    source_path.write_text(
        json.dumps(source, separators=(",", ":"), sort_keys=True),
        encoding="ascii",
    )
    absence = _write_miner_absence(tmp_path)
    if serial_journal:
        _write_serial_journal_dropin(absence)
    return claims, cmdline, config, public_path, source_path, absence


def _verify_workload(cmdline, config, public_key, source, absence):
    manifest, root = absence
    return verify_boot(
        command_line=cmdline,
        config_dir=config,
        public_key_path=public_key,
        source_manifest_path=source,
        miner_absence_path=manifest,
        absence_root=root,
        # Inside the committed fixture's issued_at..expires_at window.
        now=datetime(2026, 8, 24, 12, 10, tzinfo=timezone.utc),
        device_root=_tdx_device_root(root),
    )


@pytest.mark.parametrize("image_version", ["1.12.0", "1.13.0", "1.15.0"])
def test_workload_gpu_gate_accepts_the_exact_lease_lineage(tmp_path, image_version):
    claims, cmdline, config, public_key, source, absence = _workload_fixture(
        tmp_path, image_version=image_version
    )

    mode, envelope, environment = _verify_workload(
        cmdline, config, public_key, source, absence
    )

    assert mode == "platform"
    assert envelope["schema"] == SIGNED_WORKLOAD_CLAIMS_SCHEMA
    assert envelope["claims"] == claims
    assert environment["CHUTES_RESERVATION_ID"] == claims["lease_id"]
    assert environment["CHUTES_GPU_LEASE_ID"] == claims["lease_id"]
    assert environment["CHUTES_GPU_LEASE_GENERATION"] == str(claims["lease_generation"])
    assert environment["CHUTES_GPU_ISOLATION_UNIT_IDS"] == ",".join(
        claims["isolation_unit_ids"]
    )
    assert environment["CHUTES_GPU_SHAPE_ID"] == claims["shape_id"]
    assert environment["CHUTES_GPU_PROFILE_ID"] == claims["profile_id"]
    # The V1 allocation-group and registry-closure env does not exist in
    # this lineage.
    assert "CHUTES_GPU_ALLOCATION_GROUP_ID" not in environment
    assert "CHUTES_GPU_ALLOWED_MANIFESTS_B64" not in environment
    assert "CHUTES_MINER_HOURLY_COST" not in environment


@pytest.mark.parametrize(
    "identity",
    ["1.12.0", "01.13.0", "1.13", "1.13.0\n", "1.13.0+vms14", "1.13.0+", 113, None],
)
def test_workload_gpu_gate_rejects_mismatched_or_malformed_release_identity(
    tmp_path, identity
):
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(
        tmp_path, image_version="1.13.0"
    )
    document = json.loads(source.read_text())
    document["source_identity"] = identity
    source.write_text(json.dumps(document, separators=(",", ":"), sort_keys=True))
    with pytest.raises(
        GpuBootGateError,
        match="source identity is invalid|differs from local measured state",
    ):
        _verify_workload(cmdline, config, public_key, source, absence)


def test_workload_gpu_gate_writes_the_workload_envelope_state(tmp_path):
    claims, cmdline, config, public_key, source, absence = _workload_fixture(tmp_path)
    mode, envelope, environment = _verify_workload(
        cmdline, config, public_key, source, absence
    )
    output = tmp_path / "chutes-gpu"

    write_verified_state(output, mode, envelope, environment)

    document = json.loads((output / "verified-claims.json").read_text("ascii"))
    assert document["schema"] == SIGNED_WORKLOAD_CLAIMS_SCHEMA
    # The runner/device gate accepts exactly this envelope shape.
    parsed_claims, parsed_sha256 = parse_verified_launch_state(document)
    assert parsed_claims == claims
    assert parsed_sha256 == envelope["claims_sha256"]
    assert "CHUTES_GPU_LEASE_ID=" + claims["lease_id"] in (
        output / "verified.env"
    ).read_text("ascii")


def test_workload_gpu_gate_rejects_divergent_config_scalar(tmp_path):
    claims, cmdline, config, public_key, source, absence = _workload_fixture(tmp_path)
    (config / "chutes-reservation-id").write_text("lease-other", encoding="ascii")

    with pytest.raises(GpuBootGateError, match="differs"):
        _verify_workload(cmdline, config, public_key, source, absence)


def test_workload_gpu_gate_rejects_cross_lineage_unsigned_copy(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(tmp_path)
    v1_claims = json.loads(
        (
            Path(__file__).resolve().parents[1] / "fixtures/gpu_launch_claims_v1.json"
        ).read_text()
    )
    (config / "chutes-gpu-reservation-claims-b64").write_text(
        base64.b64encode(
            json.dumps(
                v1_claims,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        ).decode("ascii"),
        encoding="ascii",
    )

    with pytest.raises(GpuBootGateError, match="unsigned GPU claim copy"):
        _verify_workload(cmdline, config, public_key, source, absence)


@pytest.mark.parametrize(
    "schema",
    ["chutes.gpu-signed.v9", "chutes.gpu-signed-launch-claims"],
)
def test_workload_gpu_gate_fails_cross_lineage_envelopes_closed(tmp_path, schema):
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(tmp_path)
    envelope_path = config / "chutes-gpu-signed-claims-envelope-b64"
    envelope = json.loads(base64.b64decode(envelope_path.read_text(), validate=True))
    envelope["schema"] = schema
    envelope_path.write_text(
        base64.b64encode(
            json.dumps(
                envelope,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        ).decode("ascii"),
        encoding="ascii",
    )

    # A workload envelope renamed to any other schema selects the V1
    # parser, which fails the foreign claim model closed.
    with pytest.raises(GpuBootGateError, match="not canonical"):
        _verify_workload(cmdline, config, public_key, source, absence)


def test_workload_gpu_gate_rejects_unmeasured_launch_key(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(tmp_path)
    document = json.loads(source.read_text())
    document["launch_public_key_id"] = "f" * 64
    source.write_text(json.dumps(document, separators=(",", ":"), sort_keys=True))

    with pytest.raises(GpuBootGateError, match="signer differs"):
        _verify_workload(cmdline, config, public_key, source, absence)


def test_workload_gpu_gate_still_enforces_miner_absence(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(tmp_path)
    _manifest, root = absence
    unit = root / "etc/systemd/system/k3s.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("[Unit]\n")

    with pytest.raises(GpuBootGateError, match="forbidden miner components"):
        _verify_workload(cmdline, config, public_key, source, absence)


def test_verified_state_permissions_allow_unprivileged_environment_reader(tmp_path):
    output = tmp_path / "chutes-gpu"
    output.mkdir(mode=0o700)
    output.chmod(0o700)
    existing_env = output / "verified.env"
    existing_env.write_text("stale=true\n")
    existing_env.chmod(0o600)
    write_verified_state(output, "miner", {"signed": "claims"}, {"B": "2", "A": "1"})

    assert output.stat().st_mode & 0o777 == 0o755
    assert (output / "verified-claims.json").stat().st_mode & 0o777 == 0o600
    assert (output / "verified.env").stat().st_mode & 0o777 == 0o644
    assert (output / "mode-miner").stat().st_mode & 0o777 == 0o600
    assert (output / "verified.env").read_text() == "A=1\nB=2\n"
    assert output.stat().st_mode & 0o005 == 0o005
    assert (output / "verified.env").stat().st_mode & 0o004 == 0o004


@pytest.mark.parametrize(
    "mutation",
    [
        # The pinned firmware always synthesizes the load option, so the bare
        # measured sidecar is itself a contract break at the guest.
        lambda cmdline: cmdline.removeprefix("initrd=initrd "),
        lambda cmdline: f"initrd=initrd {cmdline}",
        lambda cmdline: f"{cmdline} initrd=initrd",
        lambda cmdline: cmdline.removeprefix("initrd=initrd ").replace(
            " fastboot ", " fastboot initrd=initrd "
        ),
        lambda cmdline: cmdline.replace("initrd=initrd", "initrd=other"),
    ],
)
def test_gpu_gate_requires_exactly_one_firmware_initrd_load_option(tmp_path, mutation):
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    with pytest.raises(GpuBootGateError):
        _verify(mutation(cmdline), config, public_key, source, absence)


def test_gpu_gate_refuses_an_appended_firmware_initrd_load_option_on_tdx(tmp_path):
    # The pinned TDX firmware (edk2-stable202605) prefixes the token; the appended form does
    # not pass the gate, although the claims are signed over the very sidecar it would strip to.
    claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    sidecar = cmdline.removeprefix("initrd=initrd ")
    assert (
        claims["mode_cmdline_sha256"]
        == hashlib.sha256((sidecar + "\n").encode("ascii")).hexdigest()
    )
    with pytest.raises(GpuBootGateError, match="firmware-synthesized"):
        _verify(f"{sidecar} initrd=initrd", config, public_key, source, absence)
    with pytest.raises(GpuBootGateError, match="firmware-synthesized"):
        _verify(f"{sidecar} initrd=initrd\n", config, public_key, source, absence)
    # The prefixed form, the hash bound to the sidecar, never the observed line.
    mode, _envelope, environment = _verify(
        cmdline + "\n", config, public_key, source, absence
    )
    assert mode == "platform"
    assert (
        environment["CHUTES_GPU_MODE_CMDLINE_SHA256"] == claims["mode_cmdline_sha256"]
    )


def test_sidecar_command_line_strips_only_the_firmware_load_option():
    sidecar = (
        "root=/dev/mapper/verity-root "
        f"verity.roothash={'7' * 64} fastboot {HARDENING} ro management_mode=platform"
    )
    # TDX: the firmware prefix only, the kernel's one trailing newline optional.
    assert sidecar_command_line(f"initrd=initrd {sidecar}\n", tee_type="tdx") == sidecar
    assert sidecar_command_line(f"initrd=initrd {sidecar}", tee_type="tdx") == sidecar
    for line in (
        f"{sidecar} initrd=initrd",
        f"{sidecar} initrd=initrd\n",
        sidecar,
        f"initrd=initrd {sidecar} initrd=initrd",
        f"initrd=initrd initrd=initrd {sidecar}",
    ):
        with pytest.raises(GpuBootGateError, match="firmware-synthesized"):
            sidecar_command_line(line, tee_type="tdx")
    # SEV-SNP keeps the either-end rule.
    assert sidecar_command_line(f"initrd=initrd {sidecar}\n", tee_type="sev-snp") == (
        sidecar
    )
    assert sidecar_command_line(f"{sidecar} initrd=initrd", tee_type="sev-snp") == (
        sidecar
    )
    for line in (sidecar, f"initrd=initrd {sidecar} initrd=initrd"):
        with pytest.raises(GpuBootGateError, match="firmware-synthesized"):
            sidecar_command_line(line, tee_type="sev-snp")
    for tee_type in ("snp", "amd-snp", "", "TDX"):
        with pytest.raises(GpuBootGateError, match="no kernel command line rule"):
            sidecar_command_line(f"initrd=initrd {sidecar}", tee_type=tee_type)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda line: line.replace(" fastboot ", "  fastboot ", 1),
        lambda line: line.replace(" fastboot ", "\tfastboot ", 1),
        lambda line: " " + line,
        lambda line: line + " ",
        lambda line: line + " \n",
        lambda line: line + "\n\n",
        lambda line: line + "\r\n",
        lambda line: line.replace("initrd=initrd ", "initrd=initrd  ", 1),
        lambda line: line.replace(" ro ", " ro\t", 1),
    ],
    ids=[
        "doubled-space",
        "tab",
        "leading-space",
        "trailing-space",
        "trailing-space-and-newline",
        "second-newline",
        "crlf",
        "doubled-space-after-the-token",
        "tab-before-the-mode",
    ],
)
def test_tdx_gate_refuses_every_non_canonical_whitespace_form(tmp_path, mutation):
    # The claims are signed over the canonical
    # sidecar; each line normalises to it, so a split/join comparison would admit all.
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    mutated = mutation(cmdline)
    assert mutated != cmdline and mutated.split() == cmdline.split()
    with pytest.raises(GpuBootGateError, match="firmware-synthesized"):
        _verify(mutated, config, public_key, source, absence)


@pytest.mark.parametrize("newline", ["", "\n"], ids=["bare", "one-newline"])
def test_tdx_gate_accepts_the_canonical_line_with_and_without_its_newline(
    tmp_path, newline
):
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    assert cmdline.startswith("initrd=initrd root=/dev/mapper/verity-root ")
    assert _verify(cmdline + newline, config, public_key, source, absence)[0] == (
        "platform"
    )


def test_gpu_gate_refuses_the_console_token_on_a_release_image_even_with_a_matching_signed_hash(
    tmp_path,
):
    # The sidecar carries the console token and the validator-signed
    # mode_cmdline_sha256 is that sidecar's digest, but the measured artifact source
    # declares a release build: the gate refuses.
    claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path, debug_console=True, declared_debug_console=False
    )
    assert cmdline.endswith(f" {DEBUG_CONSOLE_TOKEN}")
    sidecar = cmdline.removeprefix("initrd=initrd ")
    assert (
        claims["mode_cmdline_sha256"]
        == hashlib.sha256((sidecar + "\n").encode("ascii")).hexdigest()
    )
    assert json.loads(source.read_text())["diagnostics"]["debug_console"] is False
    with pytest.raises(GpuBootGateError, match="immutable GPU dm-verity contract"):
        _verify(cmdline, config, public_key, source, absence)


def test_gpu_gate_requires_the_console_token_a_diagnostic_image_declares(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path, debug_console=False, declared_debug_console=True
    )
    with pytest.raises(GpuBootGateError, match="declares the diagnostic console"):
        _verify(cmdline, config, public_key, source, absence)


def test_gpu_gate_refuses_an_undeclared_serial_journal_root(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path, serial_journal=True, declared_serial_journal=False
    )
    _manifest, root = absence
    assert (root / SERIAL_JOURNAL_DROPIN).is_file()
    # The gate checks the path the gpu-artifact role installs.
    assert gpu_boot_gate.SERIAL_JOURNAL_DROPIN == SERIAL_JOURNAL_DROPIN
    with pytest.raises(GpuBootGateError, match="serial-journal drop-in"):
        _verify(cmdline, config, public_key, source, absence)


def test_gpu_gate_refuses_a_declared_serial_journal_the_root_lacks(tmp_path):
    for name in ("declared-absent", "declared-present", "symlink"):
        (tmp_path / name).mkdir()
    _claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path / "declared-absent",
        serial_journal=False,
        declared_serial_journal=True,
    )
    with pytest.raises(GpuBootGateError, match="serial-journal drop-in"):
        _verify(cmdline, config, public_key, source, absence)
    # Declared and present: a diagnostic serial-journal image boots.
    _claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path / "declared-present", serial_journal=True
    )
    assert _verify(cmdline, config, public_key, source, absence)[0] == "platform"
    # A symlink counts as present (lexists): it can never hide the drop-in.
    _claims, cmdline, config, public_key, source, absence = _fixture(
        tmp_path / "symlink"
    )
    _manifest, root = absence
    link = root / SERIAL_JOURNAL_DROPIN
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(root / "nowhere")
    with pytest.raises(GpuBootGateError, match="serial-journal drop-in"):
        _verify(cmdline, config, public_key, source, absence)


def test_owner_path_reads_the_roothash_through_the_measured_record(tmp_path):
    owner_roothash = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "fixtures/gpu_owner_vm_launch_claims_v2.json"
        ).read_text()
    )["claims"]["verity_root_hash"]
    claims, cmdline, _config, _public_key, source, absence = _workload_fixture(
        tmp_path, owner_vm=True, roothash=owner_roothash
    )
    _manifest, root = absence
    device_root = _tdx_device_root(root)
    roothash = cmdline.split("verity.roothash=", 1)[1].split(" ", 1)[0]
    assert measured_kernel_mode(
        cmdline + "\n", source_manifest_path=source, device_root=device_root
    ) == ("platform", roothash)
    sidecar = cmdline.removeprefix("initrd=initrd ")
    # The TDX firmware rule and the release declaration apply on the owner path too.
    for line in (
        f"{sidecar} initrd=initrd",
        f"{cmdline} {DEBUG_CONSOLE_TOKEN}",
        cmdline.replace(" fastboot ", "  fastboot ", 1),
    ):
        with pytest.raises(GpuBootGateError):
            measured_kernel_mode(
                line, source_manifest_path=source, device_root=device_root
            )
    # The measured record decides: a record whose TEE is not the device's refuses.
    document = json.loads(source.read_text())
    document["tee_type"] = "sev-snp"
    source.write_text(json.dumps(document, separators=(",", ":"), sort_keys=True))
    with pytest.raises(GpuBootGateError, match="TEE device node"):
        measured_kernel_mode(
            cmdline, source_manifest_path=source, device_root=device_root
        )
    assert claims["verity_root_hash"] == roothash


@pytest.mark.parametrize("platform_version", ["1.12.0", "1.13.0", "1.15.0"])
def test_owner_gpu_boot_claims_keep_owner_artifact_separate_from_platform(
    tmp_path, platform_version
):
    claims, cmdline, config, public_key, source, absence = _workload_fixture(
        tmp_path, image_version=platform_version, owner_vm=True
    )
    mode, envelope, environment = _verify_workload(
        cmdline, config, public_key, source, absence
    )
    assert envelope["version"] == 2 and envelope["claims"] == claims
    assert claims["image_version"] == "tenant-root-7"
    assert claims["platform_image_version"] == platform_version
    assert environment["CHUTES_GPU_WORKLOAD_OWNER"] == claims["workload_owner_user_id"]
    assert environment["CHUTES_GPU_LEASE_ID"] == claims["lease_id"]
    assert not any(
        key in environment
        for key in (
            "CHUTES_GPU_CHUTE_ID",
            "CHUTES_GPU_CONTAINER_REPOSITORY",
            "CHUTES_GPU_DESCRIPTOR_CLOSURE_SHA256",
        )
    )
    (config / "chutes-gpu-chute-id").write_text("foreign-container")
    with pytest.raises(GpuBootGateError, match="container identity"):
        _verify_workload(cmdline, config, public_key, source, absence)


@pytest.mark.parametrize("owner_vm", [False, True])
def test_workload_cmdline_rejects_the_other_lineages_newline_encoding(
    tmp_path, owner_vm
):
    _, cmdline, config, public_key, source, absence = _workload_fixture(
        tmp_path, owner_vm=owner_vm, cmdline_newline=owner_vm
    )
    with pytest.raises(GpuBootGateError, match="command line hash differs"):
        _verify_workload(cmdline, config, public_key, source, absence)


# --- The v3 measured record and the claims fabric fields ---------

_SWITCH_SLOTS = [f"0000:c{index}:00.0" for index in range(1, 5)]


def _case_dir(tmp_path: Path, name: str) -> Path:
    directory = tmp_path / name
    directory.mkdir()
    return directory


def _record(mode: str, count: int = 0, status: str = "active") -> dict:
    return {
        "status": status,
        "multi_gpu_mode": mode,
        "nvswitch_count": count,
        "expected_gpu_identifiers": ["rtxpro6000"],
    }


@pytest.mark.parametrize(
    "record",
    [
        # a version-2 artifact-source record (``fabric_manager_required``, no multi-GPU mode)
        {
            "status": "active",
            "fabric_manager_required": False,
            "expected_gpu_identifiers": ["rtxpro6000"],
        },
        {**_record("none"), "fabric_manager_required": False},
        {
            key: value
            for key, value in _record("none").items()
            if key != "nvswitch_count"
        },
        _record("nvlink"),
        _record("none", 4),
        _record("nvle", 2),
        _record("protected-pcie", 0),
        _record("none", -1),
        {**_record("none"), "nvswitch_count": True},
        {**_record("none"), "expected_gpu_identifiers": []},
    ],
)
def test_workload_gate_admits_only_the_exact_v3_measured_record(tmp_path, record):
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(
        tmp_path, profile_record=record
    )
    with pytest.raises(GpuBootGateError, match="not an active measured"):
        _verify_workload(cmdline, config, public_key, source, absence)


def test_workload_gate_rejects_an_artifact_source_v2_manifest(tmp_path):
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(tmp_path)
    document = json.loads(source.read_text())
    document["version"] = 2
    source.write_text(json.dumps(document, separators=(",", ":"), sort_keys=True))
    with pytest.raises(GpuBootGateError, match="source identity is invalid"):
        _verify_workload(cmdline, config, public_key, source, absence)


def test_workload_gate_binds_the_signed_switch_slots_to_the_measured_switch_count(
    tmp_path,
):
    """len(claims.expected_guest_nvswitch_slots or []) == record.nvswitch_count."""

    ppcie = _record("protected-pcie", 4)
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(
        _case_dir(tmp_path, "ok"),
        claims_update={"expected_guest_nvswitch_slots": _SWITCH_SLOTS},
        profile_record=ppcie,
    )
    mode, envelope, _environment = _verify_workload(
        cmdline, config, public_key, source, absence
    )
    assert mode == "platform"
    assert envelope["claims"]["expected_guest_nvswitch_slots"] == _SWITCH_SLOTS

    cases = (
        ("no-slots", None, ppcie),
        ("three-slots", {"expected_guest_nvswitch_slots": _SWITCH_SLOTS[:3]}, ppcie),
        (
            "slots-on-none",
            {"expected_guest_nvswitch_slots": _SWITCH_SLOTS},
            _record("none"),
        ),
    )
    for name, update, record in cases:
        _claims, cmdline, config, public_key, source, absence = _workload_fixture(
            _case_dir(tmp_path, name), claims_update=update, profile_record=record
        )
        with pytest.raises(GpuBootGateError, match="NVSwitch slot count differs"):
            _verify_workload(cmdline, config, public_key, source, absence)


def test_workload_gate_binds_the_signed_nvle_mode_to_the_measured_record(tmp_path):
    """Claims nvle <=> record nvle; an inactive nvle record never boots."""

    nvle = _record("nvle")
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(
        _case_dir(tmp_path, "ok"),
        claims_update={"expected_multi_gpu_mode": "nvle"},
        profile_record=nvle,
    )
    mode, envelope, _environment = _verify_workload(
        cmdline, config, public_key, source, absence
    )
    assert mode == "platform"
    assert envelope["claims"]["expected_multi_gpu_mode"] == "nvle"

    for name, update, record in (
        ("missing-on-nvle", None, nvle),
        ("nvle-on-none", {"expected_multi_gpu_mode": "nvle"}, _record("none")),
    ):
        _claims, cmdline, config, public_key, source, absence = _workload_fixture(
            _case_dir(tmp_path, name), claims_update=update, profile_record=record
        )
        with pytest.raises(GpuBootGateError, match="multi-GPU mode differs"):
            _verify_workload(cmdline, config, public_key, source, absence)

    # The measured record is a second check: an inactive nvle record refuses even matching claims.
    _claims, cmdline, config, public_key, source, absence = _workload_fixture(
        _case_dir(tmp_path, "inactive"),
        claims_update={"expected_multi_gpu_mode": "nvle"},
        profile_record=_record("nvle", status="inactive"),
    )
    with pytest.raises(GpuBootGateError, match="not an active measured"):
        _verify_workload(cmdline, config, public_key, source, absence)


@pytest.mark.parametrize(
    "record", [_record("nvle"), _record("protected-pcie", 4)], ids=["nvle", "ppcie"]
)
def test_owner_vm_claims_never_boot_a_fabric_record(tmp_path, record):
    """Owner-VM claims V2 carry neither field, so no fabric record admits them."""

    _claims, cmdline, config, public_key, source, absence = _workload_fixture(
        tmp_path, owner_vm=True, profile_record=record
    )
    with pytest.raises(GpuBootGateError, match="differs from the measured artifact"):
        _verify_workload(cmdline, config, public_key, source, absence)


def test_the_kernel_lock_is_required_exactly_where_the_caller_says_so():
    locked = "initrd=initrd " + _platform_sidecar(
        "7" * 64, kernel_lock=KERNEL_LOCK_TOKENS
    )
    plain = "initrd=initrd " + _platform_sidecar("7" * 64)

    def mode(line, lock):
        return parse_kernel_mode(
            line, tee_type="tdx", debug_console=False, kernel_lock=lock
        )

    assert mode(locked, KERNEL_LOCK_TOKENS) == mode(plain, ()) == ("platform", "7" * 64)
    shuffled = locked.replace(
        "lockdown=integrity module.sig_enforce=1",
        "module.sig_enforce=1 lockdown=integrity",
    )
    for line, lock in (
        (plain, KERNEL_LOCK_TOKENS),
        (locked, ()),
        (shuffled, KERNEL_LOCK_TOKENS),
        (locked.replace(" module.sig_enforce=1", ""), KERNEL_LOCK_TOKENS),
    ):
        with pytest.raises(GpuBootGateError, match="dm-verity contract"):
            mode(line, lock)


# --- efi=noruntime and the SEV-SNP platform-table token -------------

_TDX_LINE = "initrd=initrd " + _platform_sidecar("7" * 64)
_SNP_LINE = "initrd=initrd " + _platform_sidecar(
    "7" * 64, platform_tables_token=SNP_PLATFORM_TABLES_TOKEN
)


def _snp_members(count: int) -> list[str]:
    return sorted(
        hashlib.sha384(f"synthetic member {index}".encode("ascii")).hexdigest()
        for index in range(count)
    )


def test_the_tdx_and_snp_suffixes_are_accepted_exactly():
    assert _TDX_LINE.endswith(" ro management_mode=platform efi=noruntime")
    assert parse_kernel_mode(_TDX_LINE, tee_type="tdx", debug_console=False) == (
        "platform",
        "7" * 64,
    )
    assert parse_kernel_mode(
        f"{_TDX_LINE} {DEBUG_CONSOLE_TOKEN}", tee_type="tdx", debug_console=True
    ) == ("platform", "7" * 64)
    assert _SNP_LINE.endswith(
        f" ro management_mode=platform efi=noruntime {SNP_PLATFORM_TABLES_TOKEN}"
    )
    assert parse_kernel_mode(_SNP_LINE, tee_type="sev-snp", debug_console=False) == (
        "platform",
        "7" * 64,
    )
    assert parse_kernel_mode(
        f"{_SNP_LINE} {DEBUG_CONSOLE_TOKEN}", tee_type="sev-snp", debug_console=True
    ) == ("platform", "7" * 64)
    # One to sixteen members, strictly ascending, 96 lowercase hex digits each.
    for count in (1, 16):
        token = PLATFORM_TABLES_KEY + ",".join(_snp_members(count))
        line = _SNP_LINE.replace(SNP_PLATFORM_TABLES_TOKEN, token)
        assert parse_kernel_mode(line, tee_type="sev-snp", debug_console=False)[0] == (
            "platform"
        )


_EFI = EFI_NORUNTIME_TOKEN


@pytest.mark.parametrize(
    "mutation",
    [
        lambda line: line.replace(f" {_EFI}", "", 1),
        lambda line: line.replace(f" {_EFI}", f" {_EFI} {_EFI}", 1),
        lambda line: line.replace(_EFI, "efi=runtime", 1),
        lambda line: line.replace(f" {_EFI}", f" {_EFI} efi=debug", 1),
        lambda line: line.replace(_EFI, "efi=noruntime,debug", 1),
        lambda line: line.replace(
            f"management_mode=platform {_EFI}", f"{_EFI} management_mode=platform", 1
        ),
        lambda line: line.replace(
            f" ro management_mode=platform {_EFI}",
            f" {_EFI} ro " "management_mode=platform",
            1,
        ),
        lambda line: f"{line} efi=nosoftreserve",
        lambda line: f"{line} {SNP_PLATFORM_TABLES_TOKEN}",
    ],
    ids=[
        "missing",
        "duplicated",
        "re-valued-efi=runtime",
        "a-second-efi=",
        "efi-with-a-second-value",
        "before-the-mode",
        "before-ro",
        "a-foreign-token",
        "a-platform-table-token-on-tdx",
    ],
)
def test_the_tdx_gate_refuses_every_efi_noruntime_mutation(tmp_path, mutation):
    mutated = mutation(_TDX_LINE)
    assert mutated != _TDX_LINE
    with pytest.raises(GpuBootGateError, match="immutable GPU dm-verity contract"):
        parse_kernel_mode(mutated, tee_type="tdx", debug_console=False)
    # The whole gate as well (the signed hash pins the fixture's own line).
    _claims, cmdline, config, public_key, source, absence = _fixture(tmp_path)
    assert cmdline == _TDX_LINE
    with pytest.raises(GpuBootGateError):
        _verify(mutation(cmdline), config, public_key, source, absence)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda line: line.replace(f" {SNP_PLATFORM_TABLES_TOKEN}", "", 1),
            "exactly one",
        ),
        (lambda line: f"{line} {SNP_PLATFORM_TABLES_TOKEN}", "exactly one"),
        (
            lambda line: line.replace(
                SNP_PLATFORM_TABLES_TOKEN,
                f"{SNP_PLATFORM_TABLES_TOKEN} {PLATFORM_TABLES_KEY}{_snp_members(1)[0]}",
                1,
            ),
            "exactly one",
        ),
        (
            lambda line: line.replace(
                f"{_EFI} {SNP_PLATFORM_TABLES_TOKEN}",
                f"{SNP_PLATFORM_TABLES_TOKEN} {_EFI}",
                1,
            ),
            "immutable GPU dm-verity contract",
        ),
        (
            lambda line: line.replace(
                f"management_mode=platform {_EFI} {SNP_PLATFORM_TABLES_TOKEN}",
                f"{SNP_PLATFORM_TABLES_TOKEN} management_mode=platform {_EFI}",
                1,
            ),
            "immutable GPU dm-verity contract",
        ),
        (
            lambda line: line.replace(f" {_EFI}", "", 1),
            "immutable GPU dm-verity contract",
        ),
        (
            lambda line: line.replace(_EFI, "efi=runtime", 1),
            "immutable GPU dm-verity contract",
        ),
        (
            lambda line: line.replace(
                SNP_PLATFORM_TABLES_TOKEN, SNP_PLATFORM_TABLES_TOKEN.upper()
            ),
            "exactly one",
        ),
        (
            lambda line: line.replace(
                SNP_PLATFORM_TABLES_TOKEN,
                PLATFORM_TABLES_KEY + ",".join(reversed(_snp_members(2))),
            ),
            "strictly ascending",
        ),
        (
            lambda line: line.replace(
                SNP_PLATFORM_TABLES_TOKEN,
                PLATFORM_TABLES_KEY + ",".join([_snp_members(1)[0]] * 2),
            ),
            "strictly ascending",
        ),
        (
            lambda line: line.replace(
                SNP_PLATFORM_TABLES_TOKEN,
                PLATFORM_TABLES_KEY + ",".join(_snp_members(17)),
            ),
            "1-16 members",
        ),
        (
            lambda line: line.replace(
                SNP_PLATFORM_TABLES_TOKEN, PLATFORM_TABLES_KEY + _snp_members(1)[0][:95]
            ),
            "1-16 members",
        ),
        (
            lambda line: line.replace(SNP_PLATFORM_TABLES_TOKEN, PLATFORM_TABLES_KEY),
            "1-16 members",
        ),
        (
            lambda line: line.replace(
                SNP_PLATFORM_TABLES_TOKEN, PLATFORM_TABLES_KEY[:-1]
            ),
            "must start with its key",
        ),
        (
            lambda line: line.replace(
                SNP_PLATFORM_TABLES_TOKEN, SNP_PLATFORM_TABLES_TOKEN + ","
            ),
            "1-16 members",
        ),
    ],
    ids=[
        "no-token",
        "two-tokens",
        "two-tokens-of-different-sets",
        "token-before-efi",
        "token-before-the-mode",
        "no-efi",
        "efi=runtime",
        "uppercase-key-and-members",
        "descending-members",
        "a-repeated-member",
        "seventeen-members",
        "a-95-digit-member",
        "an-empty-set",
        "the-bare-key",
        "a-trailing-comma",
    ],
)
def test_the_snp_gate_refuses_every_token_mutation(mutation, message):
    mutated = mutation(_SNP_LINE)
    assert mutated != _SNP_LINE
    with pytest.raises(GpuBootGateError, match=message):
        parse_kernel_mode(mutated, tee_type="sev-snp", debug_console=False)


def test_the_console_token_stays_last_on_both_tees():
    for tee_type, line in (("tdx", _TDX_LINE), ("sev-snp", _SNP_LINE)):
        last = line.split(" ")[-1]
        misplaced = line.replace(f" {last}", f" {DEBUG_CONSOLE_TOKEN} {last}", 1)
        with pytest.raises(GpuBootGateError, match="immutable GPU dm-verity contract"):
            parse_kernel_mode(misplaced, tee_type=tee_type, debug_console=True)
        # A declared console must be present; an undeclared one is refused.
        with pytest.raises(GpuBootGateError):
            parse_kernel_mode(line, tee_type=tee_type, debug_console=True)
        with pytest.raises(GpuBootGateError):
            parse_kernel_mode(
                f"{line} {DEBUG_CONSOLE_TOKEN}", tee_type=tee_type, debug_console=False
            )


def test_the_firmware_initrd_rules_hold_on_the_platform_table_lines():
    # TDX takes the firmware prefix only, SEV-SNP either end; the bare line and a doubled load
    # option are refused on both (the TDX case fails if its prefix rule admits either end).
    tdx = _TDX_LINE.removeprefix("initrd=initrd ")
    snp = _SNP_LINE.removeprefix("initrd=initrd ")
    assert sidecar_command_line(_TDX_LINE + "\n", tee_type="tdx") == tdx
    with pytest.raises(GpuBootGateError, match="firmware-synthesized"):
        sidecar_command_line(f"{tdx} initrd=initrd", tee_type="tdx")
    for line in (tdx, f"initrd=initrd {tdx} initrd=initrd"):
        with pytest.raises(GpuBootGateError, match="firmware-synthesized"):
            sidecar_command_line(line, tee_type="tdx")
    assert sidecar_command_line(_SNP_LINE, tee_type="sev-snp") == snp
    assert sidecar_command_line(f"{snp} initrd=initrd\n", tee_type="sev-snp") == snp
    for line in (snp, f"initrd=initrd {snp} initrd=initrd"):
        with pytest.raises(GpuBootGateError, match="firmware-synthesized"):
            sidecar_command_line(line, tee_type="sev-snp")
    # The appended form parses on SEV-SNP and is refused on TDX.
    assert parse_kernel_mode(
        f"{snp} initrd=initrd", tee_type="sev-snp", debug_console=False
    ) == ("platform", "7" * 64)
    with pytest.raises(GpuBootGateError, match="firmware-synthesized"):
        parse_kernel_mode(f"{tdx} initrd=initrd", tee_type="tdx", debug_console=False)
