"""Owner opt-in and pinned inputs, using synthetic receipt/tool bytes only."""

import base64
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "vm_artifact_measure", ROOT / "guest-tools/scripts/vm-artifact-measure.py"
)
measure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(measure)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def contract_digest(contract):
    contract["contract_sha256"] = digest(
        measure.canonical({k: v for k, v in contract.items() if k != "contract_sha256"})
    )


# --- the served receipt envelope the helper verifies ---------------------------

CREATED_AT = "2026-09-24T00:00:00.000000Z"
MODE_NONE = {"mode": "none", "entries": []}
OWNER_IMAGE = digest(b"synthetic-platform-image")


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


def write_receipt_key(root):
    """A generated Ed25519 receipt signer: receipt.key (test-only) and receipt.pub."""
    key = Ed25519PrivateKey.generate()
    (root / "receipt.key").write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    (root / "receipt.pub").write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    return key


def receipt_key(root):
    return serialization.load_pem_private_key(
        (root / "receipt.key").read_bytes(), password=None
    )


def key_id(key):
    return digest(
        key.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )


def sign_envelope(platform, key, *, created_at=CREATED_AT, transparency=None, v1=False):
    """Sign the served envelope: the v2 message, or (v1=True) the v1 message the helper refuses."""
    receipt_id = digest(measure.canonical(platform["receipt_document"]) + b"\n")
    transparency = copy.deepcopy(MODE_NONE if transparency is None else transparency)
    if v1:
        message = (receipt_id + created_at).encode("ascii")
    else:
        message = measure.receipt_envelope_message(receipt_id, created_at, transparency)
    signature = {
        "key_id": key_id(key),
        "algorithm": "ed25519",
        "signature": b64(key.sign(message)),
    }
    if not v1:
        signature["version"] = 2
    platform["receipt_id"] = receipt_id
    platform["receipt_envelope"] = {
        "created_at": created_at,
        "receipt_signature": signature,
        "transparency": transparency,
    }


def bind_pins(platform, compute_type):
    """Served pins name their signed rows; the rows copy the configured pin (as the Chutes validator
    does)."""
    rows = []
    for index, pin in enumerate(platform["pins"]):
        pin.setdefault("name", f"owner-platform-pin-{index}")
        pin.setdefault("image_sha256", OWNER_IMAGE)
        pin.setdefault("provider", "bare-metal")
        pin.setdefault("config_fingerprint", "e" * 64)
        rows.append(
            {
                "name": pin["name"],
                "role": "gpu" if compute_type == "gpu" else "chute",
                "origin": "predicted-only",
                "reproduced": False,
                "image_sha256": pin["image_sha256"],
                **{field: pin.get(field) for field in measure.SIGNED_PIN_FIELDS},
            }
        )
    platform["receipt_document"]["expected_measurements"] = rows


def seal(contract, root, **envelope):
    """Complete identity, posture, signed pin rows, receipt id, v2 envelope and digest."""
    key = receipt_key(root)
    for tee, platform in contract["platforms"].items():
        receipt = platform["receipt_document"]
        # The signed release identity the Chutes validator serves under the contract's labels.
        receipt["tee_type"] = tee
        receipt["compute_type"] = contract.get("compute_type", "cpu")
        receipt.setdefault("channel", contract["channel"])
        receipt.setdefault("release_id", f"owner-test-release-{tee}")
        platform.setdefault("source_release_id", receipt["release_id"])
        posture = receipt.setdefault("posture", {})
        for field in ("debug", "rc", "dev_overrides_applied", "unsigned_debug"):
            posture.setdefault(field, False)
        for pin in platform["pins"]:
            pin.setdefault("tee_type", tee)
        bind_pins(platform, contract.get("compute_type", "cpu"))
        sign_envelope(platform, key, **envelope)
    contract_digest(contract)
    return root / "receipt.pub"


def synthetic_l0(root, *, tee, channel, compute_type="cpu", publisher=None):
    """A publisher-signed L0 publication summary (the nine keys of a receipt's ``l0`` block) and a
    publisher key registry."""
    publisher = publisher or Ed25519PrivateKey.generate()
    squashfs = digest(b"synthetic-l0-squashfs")
    manifest = {
        "schema": "chutes.l0-bootstrap",
        "version": 3,
        "tee_type": tee,
        "channel": channel,
        "compute_type": compute_type,
        "key_id": "owner-test-l0-publisher",
        "key_epoch": 1,
        "generation": 7,
        "l0_version": "l0-test-7",
        "issued_at": "2026-09-20T00:00:00Z",
        "expires_at": "2026-09-26T00:00:00Z",
        "squashfs": {"sha256": squashfs},
        "kernel": {"sha256": digest(b"synthetic-l0-kernel")},
        "initrd": {"sha256": digest(b"synthetic-l0-initrd")},
        "cmdline": {"sha256": digest(b"synthetic-l0-cmdline")},
    }
    # L0 manifests are signed as sorted compact ASCII JSON without a trailing newline.
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(
        "ascii"
    )
    summary = {
        "version": manifest["l0_version"],
        "squashfs_sha256": squashfs,
        "generation": manifest["generation"],
        "manifest_digest": digest(encoded),
        "key_id": manifest["key_id"],
        "key_epoch": manifest["key_epoch"],
        "signed_manifest": {
            "manifest": manifest,
            "signature": b64(publisher.sign(encoded)),
        },
        "storage_closure_present": False,
        "storage_closure_exempt": False,
    }
    registry = root / "l0-publisher-keys.json"
    registry.write_text(
        json.dumps(
            {
                "schema": "chutes.l0-publisher-keys",
                "version": 1,
                "keys": [
                    {
                        "key_id": manifest["key_id"],
                        "epoch": manifest["key_epoch"],
                        "public_key": b64(
                            publisher.public_key().public_bytes(
                                serialization.Encoding.Raw,
                                serialization.PublicFormat.Raw,
                            )
                        ),
                        "enabled": True,
                        "not_before": "2026-01-01T00:00:00Z",
                        "not_after": "2027-01-01T00:00:00Z",
                    }
                ],
            }
        )
    )
    return summary, registry


RTXPRO_1GPU_CONTRACT = (
    ROOT / "tests/fixtures/gpu_platform_profile_contract_rtxpro_1gpu_v1.json"
)


@pytest.fixture
def inputs(tmp_path):
    write_receipt_key(tmp_path)
    # The owner's provenance key: a regular file the (stubbed) verifier's cosign would read.
    (tmp_path / "provenance.pub").write_text("synthetic provenance public key\n")

    def prepare(
        tee="tdx", status="predicted-only", declared=False, debug=None, l0=False
    ):
        if debug is None:
            debug = status != "hardware-qualified"
        tools = {}
        for name in ("firmware", "qemu", "tdx_measure_binary", "snp_measure_binary"):
            path = tmp_path / name
            path.write_bytes(("synthetic-" + name).encode())
            tools[name] = str(path)
        tools["tdx_measure_binary_sha256"] = measure.sha_file(
            Path(tools["tdx_measure_binary"])
        )
        lock = {
            "schema": "chutes.snp-measure-tool-lock.v1",
            "version": 1,
            "tool_version": "0.0.12",
            "wheel_sha256": "a" * 64,
            "binary_sha256": measure.sha_file(Path(tools["snp_measure_binary"])),
        }
        lock_path = tmp_path / "snp-lock.json"
        lock_path.write_text(json.dumps(lock))
        tools["snp_tool_lock"] = str(lock_path)
        (tmp_path / "tools.json").write_text(json.dumps(tools))
        for name in ("root.qcow2", "kernel", "initrd", "rtmr3"):
            (tmp_path / name).write_bytes(("synthetic-" + name).encode())
        (tmp_path / "verity-roothash").write_text("b" * 64)
        (tmp_path / "cmdline").write_text(
            "root=/dev/mapper/verity-root verity.roothash=" + "b" * 64 + " fastboot "
            "panic=1 systemd.import_credentials=no systemd.ssh_auto=no ro"
        )
        (tmp_path / "artifact.json").write_text(
            json.dumps(
                {
                    "name": "owner-test",
                    "artifact_version": "1.0.0",
                    "guest_integration_version": "1.0.0",
                    "ssh": True,
                    "allowed_custody_policy_ids": ["c" * 64],
                }
            )
        )
        launch = {"firmware_sha256": measure.sha_file(Path(tools["firmware"]))}
        profile = {"id": "2vcpu-8g", "vcpus": 2, "memory_mib": 8192}
        if tee == "tdx":
            launch.update(
                boot_mode="direct",
                sha256="d" * 64,
                qemu_binary_sha256=measure.sha_file(Path(tools["qemu"])),
                qemu_package_version="1:10.2.1+test",
                machine_type="pc-q35-10.2",
                kernel_measurement_mode="efi-image-as-is",
            )
        else:
            launch.update(
                policy=196608,
                vcpu_type="EPYC-v4",
                vmm_type="QEMU",
                tool={"name": "sev-snp-measure", "version": lock["tool_version"]},
            )
        provenance = {
            "schema_version": 2,
            "tee_type": tee,
            "provider": "bare-metal",
            "role": "chute",
            "launch_contract": launch,
            "required_profiles": [profile],
        }
        payload = (measure.canonical(provenance) + b"\n").decode()
        chain = {
            "firmware": {"sha256": launch["firmware_sha256"]},
            "qemu": {
                "binary_sha256": measure.sha_file(Path(tools["qemu"])),
                "package_version": "1:10.2.1+test",
            },
            "sev_snp_measure": {
                "version": lock["tool_version"],
                "wheel_sha256": lock["wheel_sha256"],
            },
        }
        receipt = {
            "channel": "dev-test",
            "qualification": {"status": status},
            "posture": {"unsigned_debug": False, "debug": debug},
            "build_inputs": (
                {
                    "status": "declared",
                    "records": [{"role": "chute", "toolchain": chain}],
                }
                if declared
                else {"status": "not-declared"}
            ),
            "provenance": [
                {
                    "role": "chute",
                    "payload": payload,
                    "payload_sha256": digest(payload.encode()),
                    "signature": "synthetic-signature",
                }
            ],
        }
        pin = {
            "vcpus": 2,
            "memory_mib": 8192 if tee == "tdx" else None,
            "profile_id": profile["id"] if tee == "tdx" else None,
            # A signed measurement field, bound to the receipt's expected_measurements row.
            **({"mrtd": "a" * 96} if tee == "tdx" else {"measurement": "f" * 96}),
        }
        contract = {
            "schema": "chutes.vm-platform-contract.v1",
            "version": 1,
            "channel": "dev-test",
            "platforms": {tee: {"receipt_document": receipt, "pins": [pin]}},
        }
        if l0:
            # A receipt carries its L0 publication in its ``l0`` block.
            receipt["l0"], _ = synthetic_l0(tmp_path, tee=tee, channel="dev-test")
        seal(contract, tmp_path)
        return tmp_path, contract, tools, launch

    return prepare


def plan(inputs, tee="tdx", **kwargs):
    root, contract, tools, launch = inputs(tee=tee, **kwargs)
    result = measure.prepare_plan(
        root,
        contract,
        tee,
        measure.parse_shapes("2:8192"),
        allow_development_platform=True,
    )
    return result, contract, tools, launch


@pytest.mark.parametrize("status", ["predicted-only", "dev-static"])
@pytest.mark.parametrize("debug", [False, True])
def test_development_requires_explicit_opt_in_and_preserves_receipt(
    inputs, status, debug
):
    root, contract, _, _ = inputs(status=status, debug=debug)
    original = copy.deepcopy(contract)
    with pytest.raises(ValueError, match="explicit owner opt-in"):
        measure.prepare_plan(root, contract, "tdx", measure.parse_shapes("2:8192"))
    result = measure.prepare_plan(
        root,
        contract,
        "tdx",
        measure.parse_shapes("2:8192"),
        allow_development_platform=True,
    )
    assert result["development_platform"] is True
    assert result["toolchain"] is None
    assert (
        result["provenance_base"]["platform_contract_sha256"]
        == contract["contract_sha256"]
    )
    assert contract == original


@pytest.mark.parametrize("debug_source", ["receipt", "pin"])
def test_debug_platform_requires_opt_in_even_when_hardware_qualified(
    inputs, debug_source
):
    root, contract, _, _ = inputs(
        status="hardware-qualified", declared=True, debug=False
    )
    platform = contract["platforms"]["tdx"]
    if debug_source == "receipt":
        platform["receipt_document"]["posture"]["debug"] = True
    else:
        platform["pins"][0]["debug"] = True
    contract_digest(contract)
    original = copy.deepcopy(contract)
    with pytest.raises(ValueError, match="explicit owner opt-in"):
        measure.prepare_plan(root, contract, "tdx", measure.parse_shapes("2:8192"))
    result = measure.prepare_plan(
        root,
        contract,
        "tdx",
        measure.parse_shapes("2:8192"),
        allow_development_platform=True,
    )
    assert result["development_platform"] is True
    assert contract == original
    assert (
        platform["receipt_document"]["qualification"]["status"] == "hardware-qualified"
    )


def test_production_still_requires_exact_build_record_even_with_opt_in(inputs):
    root, contract, _, _ = inputs(status="hardware-qualified")
    for opt_in in (False, True):
        with pytest.raises(ValueError, match="exact toolchain build record"):
            measure.platform_inputs(contract, "tdx", allow_development_platform=opt_in)
    root, contract, _, _ = inputs(status="hardware-qualified", declared=True)
    result = measure.prepare_plan(root, contract, "tdx", measure.parse_shapes("2:8192"))
    assert result["development_platform"] is False
    assert result["toolchain"] is not None


@pytest.mark.parametrize(
    "mutation",
    [
        "unknown-status",
        "unsigned",
        "no-signature",
        "bad-digest",
        "false-record",
        "wrong-profile",
    ],
)
def test_development_rejects_incomplete_or_changed_authority(inputs, mutation):
    _, contract, _, _ = inputs()
    platform = contract["platforms"]["tdx"]
    receipt = platform["receipt_document"]
    if mutation == "unknown-status":
        receipt["qualification"]["status"] = "unknown"
    elif mutation == "unsigned":
        receipt["posture"]["unsigned_debug"] = True
    elif mutation == "no-signature":
        receipt["provenance"][0]["signature"] = ""
    elif mutation == "bad-digest":
        receipt["provenance"][0]["payload_sha256"] = "0" * 64
    elif mutation == "false-record":
        receipt["build_inputs"] = {"status": "declared", "records": []}
    else:
        platform["pins"][0]["memory_mib"] = 16384
    contract_digest(contract)
    with pytest.raises(ValueError):
        measure.platform_inputs(contract, "tdx", allow_development_platform=True)


def local_tdx(monkeypatch, launch, **changes):
    sys.path.insert(0, str(ROOT / "host-tools/scripts"))
    from chutes.guest import tdx_profiles

    values = dict(
        digest_sha256=launch["sha256"],
        qemu_binary_sha256=launch["qemu_binary_sha256"],
        qemu_package_version=launch["qemu_package_version"],
        machine_type=launch["machine_type"],
        by_id=lambda _: SimpleNamespace(vcpus=2, memory_mib=8192),
    )
    values.update(changes)
    monkeypatch.setattr(
        tdx_profiles, "load_tdx_launch_contract", lambda: SimpleNamespace(**values)
    )


HARDENED_CMDLINE = (
    "root=/dev/mapper/verity-root verity.roothash=" + "b" * 64 + " fastboot "
    "panic=1 systemd.import_credentials=no systemd.ssh_auto=no ro"
)


@pytest.mark.parametrize(
    ("cmdline", "message"),
    [
        # An un-hardened line and each token dropped.
        ("verity.roothash=" + "b" * 64, "panic=1 must be present exactly once"),
        (HARDENED_CMDLINE.replace(" panic=1", ""), "panic=1 must be present"),
        (
            HARDENED_CMDLINE.replace(" systemd.import_credentials=no", ""),
            "systemd.import_credentials=no must be present",
        ),
        (
            HARDENED_CMDLINE.replace(" systemd.ssh_auto=no", ""),
            "systemd.ssh_auto=no must be present",
        ),
        # Duplicated or re-valued (the kernel takes the last value).
        (HARDENED_CMDLINE + " panic=0", "panic=1 must be present exactly once"),
        (HARDENED_CMDLINE + " panic=1", "panic=1 must be present exactly once"),
        (
            HARDENED_CMDLINE.replace(
                "systemd.import_credentials=no", "systemd.import_credentials=yes"
            ),
            "systemd.import_credentials=no must be present",
        ),
        (
            HARDENED_CMDLINE.replace("systemd.ssh_auto=no", "systemd.ssh_auto=yes"),
            "systemd.ssh_auto=no must be present",
        ),
        # break= joins the denylist; the bare token is initramfs-tools' break=premount.
        (HARDENED_CMDLINE + " break=premount", "unsupported boot override"),
        (HARDENED_CMDLINE + " break", "unsupported boot override"),
        (HARDENED_CMDLINE + " systemd.debug_shell=1", "unsupported boot override"),
    ],
)
def test_prepare_plan_requires_the_hardened_cmdline(inputs, cmdline, message):
    root, contract, _, _ = inputs()
    (root / "cmdline").write_text(cmdline)
    with pytest.raises(ValueError, match=message):
        measure.prepare_plan(
            root,
            contract,
            "tdx",
            measure.parse_shapes("2:8192"),
            allow_development_platform=True,
        )


def test_prepare_plan_refuses_the_hardened_cmdline_in_another_order(inputs):
    # The exact owner-line grammar: an owner line is the owner image build's line word for
    # word, so the same tokens in another order are an unhardened command line.
    root, contract, _, _ = inputs()
    assert (root / "cmdline").read_text() == HARDENED_CMDLINE
    reordered = (
        "systemd.ssh_auto=no root=/dev/mapper/verity-root panic=1 verity.roothash="
        + "b" * 64
        + " fastboot ro systemd.import_credentials=no"
    )
    (root / "cmdline").write_text(reordered)
    with pytest.raises(
        ValueError, match="^unhardened command line: not a line the owner image build"
    ):
        measure.prepare_plan(
            root,
            contract,
            "tdx",
            measure.parse_shapes("2:8192"),
            allow_development_platform=True,
        )
    (root / "cmdline").write_text(HARDENED_CMDLINE)
    result = measure.prepare_plan(
        root,
        contract,
        "tdx",
        measure.parse_shapes("2:8192"),
        allow_development_platform=True,
    )
    assert result["provenance_base"]["cmdline"] == HARDENED_CMDLINE
    assert measure.CMDLINE_HARDENING_TOKENS == (
        "panic=1",
        "systemd.import_credentials=no",
        "systemd.ssh_auto=no",
    )


def test_development_tdx_uses_real_local_hashes_and_contract(inputs, monkeypatch):
    result, _, _, launch = plan(inputs)
    local_tdx(monkeypatch, launch)
    measure.verify_local_tools(result, "tdx")
    # The offline path must use the same fixed owner disk controller as the L0.
    assert "--owner-vm" in result["commands"][0]


@pytest.mark.parametrize("field", ["firmware", "qemu", "tdx_measure_binary"])
def test_development_tdx_rejects_changed_local_binary(inputs, monkeypatch, field):
    result, _, tools, launch = plan(inputs)
    local_tdx(monkeypatch, launch)
    Path(tools[field]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        measure.verify_local_tools(result, "tdx")


@pytest.mark.parametrize(
    "field,value",
    [
        ("digest_sha256", "0" * 64),
        ("qemu_package_version", "other"),
        ("machine_type", "other"),
        ("by_id", lambda _: SimpleNamespace(vcpus=4, memory_mib=8192)),
    ],
)
def test_development_tdx_rejects_changed_installed_contract(
    inputs, monkeypatch, field, value
):
    result, _, _, launch = plan(inputs)
    local_tdx(monkeypatch, launch, **{field: value})
    with pytest.raises(ValueError, match="differs"):
        measure.verify_local_tools(result, "tdx")


def test_a_cpu_measurement_needs_no_local_qemu_but_the_signed_profile_contract(inputs, monkeypatch):
    result, _, _, launch = plan(inputs)
    del result["tools"]["qemu"]
    local_tdx(monkeypatch, launch)
    measure.verify_local_tools(result, "tdx")
    local_tdx(monkeypatch, launch, digest_sha256="0" * 64)
    with pytest.raises(ValueError, match="differs"):
        measure.verify_local_tools(result, "tdx")


def test_development_snp_requires_no_qemu_input(inputs):
    result, _, _, _ = plan(inputs, "sev-snp")
    del result["tools"]["qemu"]
    measure.verify_local_tools(result, "sev-snp")
    assert "qemu" not in result["commands"][0]


@pytest.mark.parametrize(
    "mutation", ["undeclared", "wheel", "version", "binary", "schema", "bool-version"]
)
def test_development_snp_rejects_unapproved_or_changed_lock(inputs, mutation):
    result, _, tools, _ = plan(inputs, "sev-snp")
    path = Path(tools["snp_tool_lock"])
    lock = json.loads(path.read_text())
    if mutation == "undeclared":
        lock = {"schema": lock["schema"], "version": 1, "status": "not-declared"}
    elif mutation == "wheel":
        lock["wheel_sha256"] = "not-declared"
    elif mutation == "version":
        lock["tool_version"] = "different"
    elif mutation == "binary":
        lock["binary_sha256"] = "0" * 64
    elif mutation == "schema":
        lock["schema"] = "unknown"
    else:
        lock["version"] = True
    path.write_text(json.dumps(lock))
    with pytest.raises(ValueError):
        measure.verify_local_tools(result, "sev-snp")


def test_development_snp_takes_a_lock_with_the_distribution_digest(inputs):
    """A re-recorded lock also names the installed distribution
    (snp-measure.py checks it where the tool runs); here the key is optional and held to its form.
    """
    result, _, tools, _ = plan(inputs, "sev-snp")
    path = Path(tools["snp_tool_lock"])
    lock = json.loads(path.read_text())
    measure.verify_local_tools(result, "sev-snp")
    path.write_text(json.dumps({**lock, "distribution_sha256": "c" * 64}))
    measure.verify_local_tools(result, "sev-snp")
    for bad in ({"distribution_sha256": "not-declared"}, {"other_sha256": "c" * 64}):
        path.write_text(json.dumps({**lock, **bad}))
        with pytest.raises(ValueError, match="owner-approved declared"):
            measure.verify_local_tools(result, "sev-snp")


def test_declared_snp_wheel_cannot_be_overridden_in_development(inputs):
    result, _, tools, _ = plan(inputs, "sev-snp", declared=True)
    path = Path(tools["snp_tool_lock"])
    lock = json.loads(path.read_text())
    lock["wheel_sha256"] = "f" * 64
    path.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="pinned wheel"):
        measure.verify_local_tools(result, "sev-snp")


def snp_tool_contract(inputs, version, wheel_sha256):
    """A qualified SEV-SNP contract whose build record names the bare tool version 0.0.13 and whose
    signed launch tool names `version` (on bare metal, the tool's own --version line) and `wheel_sha256`.
    """
    root, contract, tools, _ = inputs(
        tee="sev-snp", status="hardware-qualified", declared=True
    )
    receipt = contract["platforms"]["sev-snp"]["receipt_document"]
    receipt["build_inputs"]["records"][0]["toolchain"]["sev_snp_measure"] = {
        "version": "0.0.13",
        "wheel_sha256": "a" * 64,
    }
    entry = receipt["provenance"][0]
    provenance = json.loads(entry["payload"])
    provenance["launch_contract"]["tool"] = {
        "name": "sev-snp-measure",
        "version": version,
        "wheel_sha256": wheel_sha256,
    }
    payload = (measure.canonical(provenance) + b"\n").decode()
    entry.update(payload=payload, payload_sha256=digest(payload.encode()))
    seal(contract, root)
    return root, contract, tools


def test_snp_contract_takes_the_tool_version_line_for_the_bare_version(inputs):
    root, contract, tools = snp_tool_contract(
        inputs, "sev-snp-measure 0.0.13", "a" * 64
    )
    _, launch, toolchain = measure.platform_inputs(contract, "sev-snp")
    assert launch["tool"]["version"] == "sev-snp-measure 0.0.13"
    assert toolchain["sev_snp_measure"]["version"] == "0.0.13"
    path = Path(tools["snp_tool_lock"])
    path.write_text(
        json.dumps(
            {**json.loads(path.read_text()), "tool_version": "sev-snp-measure 0.0.13"}
        )
    )
    result = measure.prepare_plan(
        root, contract, "sev-snp", measure.parse_shapes("2:8192")
    )
    measure.verify_local_tools(result, "sev-snp")


@pytest.mark.parametrize(
    "version, wheel_sha256",
    [
        ("sev-snp-measure 0.0.12", "a" * 64),
        ("0.0.12", "a" * 64),
        ("sev-snp-measure 0.0.13", "f" * 64),
    ],
)
def test_snp_contract_refuses_another_tool_version_or_wheel(
    inputs, version, wheel_sha256
):
    _, contract, _ = snp_tool_contract(inputs, version, wheel_sha256)
    with pytest.raises(ValueError, match="unsupported SNP launch contract"):
        measure.platform_inputs(contract, "sev-snp")


@pytest.mark.parametrize(
    "value, expected",
    [
        ("sev-snp-measure 0.0.13", "0.0.13"),
        ("0.0.13", "0.0.13"),
        ("other 0.0.13", "other 0.0.13"),
        ("sev-snp-measure  0.0.13", "sev-snp-measure  0.0.13"),
    ],
)
def test_snp_tool_version(value, expected):
    assert measure.snp_tool_version(value) == expected


def test_cli_opt_in_is_required_for_a_development_preview(inputs, capsys):
    root, contract, _, _ = inputs()
    path = root / "contract.json"
    path.write_text(json.dumps(contract))
    argv = [
        "--artifact-dir",
        str(root),
        "--platform-contract",
        str(path),
        "--tee-type",
        "tdx",
        "--shapes",
        "2:8192",
        "--receipt-key",
        str(root / "receipt.pub"),
    ]
    with pytest.raises(ValueError, match="explicit owner opt-in"):
        measure.main(argv)
    assert measure.main([*argv, "--allow-development-platform"]) == 0
    assert json.loads(capsys.readouterr().out)["development_platform"] is True


@pytest.fixture
def gpu_inputs(inputs, monkeypatch):
    from chutes.guest import gpu_tdx_profiles

    # The installed contract the GPU checks compare with is the same RTX PRO 6000 1-GPU contract.
    load = gpu_tdx_profiles.load_gpu_platform_profile_contract
    rtxpro_1gpu = load(RTXPRO_1GPU_CONTRACT)
    monkeypatch.setattr(
        gpu_tdx_profiles,
        "load_gpu_platform_profile_contract",
        lambda path=None: rtxpro_1gpu if path is None else load(path),
    )
    root, contract, tools, launch = inputs()
    # The line the GPU owner build emits: efi=noruntime exactly once, after management_mode=platform
    # (the exact grammar refuses "... ro efi=noruntime").
    (root / "cmdline").write_text(
        (root / "cmdline").read_text() + " management_mode=platform efi=noruntime"
    )
    # The RTX PRO 6000 1-GPU contract (two 1-GPU shapes with identical CPU and RAM).
    profiles = measure.read_document(RTXPRO_1GPU_CONTRACT)
    profile = next(p for p in profiles["profiles"] if p["status"] == "active")
    contract_hash = digest(measure.canonical(profiles) + b"\n")
    qemu = root / "qemu-system-x86_64"
    Path(tools["qemu"]).rename(qemu)
    tools["qemu"] = str(qemu)
    environment = {
        "profile_id": profile["profile_id"],
        "firmware_filename": "OVMF.inteltdx.fd",
        "firmware_sha256": launch["firmware_sha256"],
        "qemu_binary": qemu.name,
        "qemu_binary_sha256": launch["qemu_binary_sha256"],
        "qemu_package": "qemu-system-x86",
        "qemu_package_version": launch["qemu_package_version"],
        "machine_type": launch["machine_type"],
        "cpu": "host",
        "predictor_cpu": "max",
    }
    receipt = contract["platforms"]["tdx"]["receipt_document"]
    measurements, pins = [], []
    for shape in profile["shapes"]:
        values = {
            "mrtd": "a" * 96,
            "boot_rtmrs": {f"RTMR{i}": str(i) * 96 for i in range(4)},
            "runtime_rtmrs": {f"RTMR{i}": str(i) * 96 for i in range(4)},
        }
        measurements.append(
            {
                "name": shape["measurement_name"],
                "profile_id": profile["profile_id"],
                "shape_id": shape["shape_id"],
                "management_mode": "platform",
                "values": values,
            }
        )
        pins.append(
            {
                "name": shape["measurement_name"],
                "gpu_profile_id": profile["profile_id"],
                "gpu_launch_shape_id": shape["shape_id"],
                "compute_type": "gpu",
                "tee_type": "tdx",
                "management_mode": "platform",
                "vcpus": shape["vcpus"],
                "memory_mib": shape["memory_mib"],
                "gpu_count": shape["gpu_count"],
                "expected_gpus": [profile["gpu_identifier"]],
                "gpu_expected_guest_pci_slots": shape["guest_pci_slot_map"],
                "gpu_profile_contract_sha256": contract_hash,
                "mrtd": "a" * 96,
                "rtmr0": "0" * 96,
            }
        )
    p = {
        "schema_version": 4,
        "compute_type": "gpu",
        "tee_type": "tdx",
        "provider": "bare-metal",
        "role": "gpu",
        "supported_management_modes": ["platform"],
        "platform_profile_contract": profiles,
        "platform_profile_contract_sha256": contract_hash,
        "artifacts": {
            "boot_mode": "direct",
            "root_mode": "dm-verity",
            "kernel_measurement_mode": "efi-image-as-is",
        },
        "launch_environments": [environment],
        "measurements": measurements,
    }
    payload = (measure.canonical(p) + b"\n").decode()
    receipt["provenance"] = [
        {
            "role": "gpu",
            "payload": payload,
            "payload_sha256": digest(payload.encode()),
            "signature": "synthetic-signature",
        }
    ]
    contract["platforms"]["tdx"]["pins"] = pins
    contract.update(
        schema="chutes.vm-platform-contract.v2", version=2, compute_type="gpu"
    )
    seal(contract, root)
    local_env = {
        key: value
        for key, value in environment.items()
        if key not in {"firmware_sha256", "qemu_binary_sha256"}
    }
    local_env.update(
        firmware=tools["firmware"],
        qemu_binary=tools["qemu"],
        qemu_distribution="ubuntu:26.04",
    )
    env_file = root / "gpu-environments.json"
    env_file.write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-prediction-environments",
                "version": 2,
                "profiles": [local_env],
            }
        )
    )
    tools["gpu_launch_environments"] = str(env_file)
    (root / "tools.json").write_text(json.dumps(tools))
    return root, contract, tools, profile


def gpu_plan(gpu_inputs, *, shape_index=0, **kwargs):
    root, contract, _, profile = gpu_inputs
    shape = profile["shapes"][shape_index]
    return measure.prepare_plan(
        root,
        contract,
        "tdx",
        [{k: shape[k] for k in ("vcpus", "memory_mib")}],
        compute_type="gpu",
        gpu_profile_id=profile["profile_id"],
        gpu_shape_id=shape["shape_id"],
        allow_development_platform=True,
        **kwargs,
    )


def test_gpu_owner_uses_signed_physical_shape_despite_identical_cpu_ram(gpu_inputs):
    first = gpu_plan(gpu_inputs)
    second = gpu_plan(gpu_inputs, shape_index=1)
    a, b = first["shapes"][0], second["shapes"][0]
    assert (a["vcpus"], a["memory_mib"]) == (b["vcpus"], b["memory_mib"])
    assert a["profile_id"] != b["profile_id"]
    assert a["gpu"]["guest_pci_slots"] != b["gpu"]["guest_pci_slots"]
    assert first["provenance_base"]["schema"] == "chutes.vm-artifact-provenance.v2"
    assert first["provenance_base"]["compute_type"] == "gpu"
    assert "--owner-vm" in first["commands"][0]
    assert (
        first["commands"][0][first["commands"][0].index("--gpu-shape-id") + 1]
        == a["gpu"]["shape_id"]
    )
    measure.verify_local_tools(first, "tdx")


def test_gpu_contract_cannot_enter_cpu_or_unapproved_development_path(gpu_inputs):
    root, contract, _, profile = gpu_inputs
    shape = profile["shapes"][0]
    with pytest.raises(ValueError, match="digest/shape"):
        measure.platform_inputs(contract, "tdx", allow_development_platform=True)
    with pytest.raises(ValueError, match="explicit owner opt-in"):
        measure.prepare_plan(
            root,
            contract,
            "tdx",
            [{k: shape[k] for k in ("vcpus", "memory_mib")}],
            compute_type="gpu",
            gpu_profile_id=profile["profile_id"],
            gpu_shape_id=shape["shape_id"],
        )


@pytest.mark.parametrize("selector", ["unknown", "b200-8gpu"])
def test_gpu_unknown_or_inactive_profile_refused(gpu_inputs, selector):
    root, contract, _, _ = gpu_inputs
    with pytest.raises(ValueError, match="unsupported or inactive"):
        measure.prepare_plan(
            root,
            contract,
            "tdx",
            measure.parse_shapes("14:114688"),
            compute_type="gpu",
            gpu_profile_id=selector,
            gpu_shape_id="unpublished",
            allow_development_platform=True,
        )


@pytest.mark.parametrize(
    "field", ["mrtd", "rtmr0", "gpu_expected_guest_pci_slots", "gpu_count"]
)
def test_gpu_unsigned_pin_projection_cannot_override_signed_provenance(
    gpu_inputs, field
):
    _, contract, _, _ = gpu_inputs
    contract["platforms"]["tdx"]["pins"][0][field] = "changed"
    contract_digest(contract)
    with pytest.raises(ValueError, match="differs from signed provenance"):
        gpu_plan(gpu_inputs)


@pytest.mark.parametrize("field", ["qemu", "firmware", "tdx_measure_binary"])
def test_gpu_changed_local_binary_refused(gpu_inputs, field):
    plan = gpu_plan(gpu_inputs)
    Path(plan["tools"][field]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        measure.verify_local_tools(plan, "tdx")


def test_gpu_environment_package_cannot_override_signed_qemu(gpu_inputs):
    plan = gpu_plan(gpu_inputs)
    path = Path(plan["tools"]["gpu_launch_environments"])
    document = json.loads(path.read_text())
    document["profiles"][0]["qemu_package_version"] = "other"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="environment differs"):
        measure.verify_local_tools(plan, "tdx")


def test_gpu_provenance_preserves_firmware_topology_and_owner_image(gpu_inputs):
    plan = gpu_plan(gpu_inputs)
    shape = plan["shapes"][0]
    values = {
        "mrtd": "a" * 96,
        "boot_rtmrs": {f"RTMR{i}": str(i) * 96 for i in range(4)},
        "runtime_rtmrs": {f"RTMR{i}": str(i) * 96 for i in range(4)},
    }
    row = {
        "profile_id": shape["gpu"]["profile_id"],
        "shape_id": shape["gpu"]["shape_id"],
        "management_mode": "platform",
        "values": values,
    }
    result = measure.assemble_provenance(plan, "tdx", [{"measurements": [row]}])
    assert result["measurements"][0]["gpu"] == shape["gpu"]
    assert result["measurements"][0]["scratch_gb"] == shape["scratch_gb"]
    assert result["measurements"][0]["profile_id"] == shape["profile_id"]
    values["boot_rtmrs"]["RTMR0"] = "c" * 96
    with pytest.raises(ValueError, match="firmware/topology"):
        measure.assemble_provenance(plan, "tdx", [{"measurements": [row]}])


MISSING = object()


def static_form(contract, *edits):
    """Replace the fixture's signed v4 GPU provenance with its signed dev-static form.

    Each edit is a (dotted path, value) change applied to the static document before it
    is serialised, so the payload and contract digests always match the changed bytes.
    """
    receipt = contract["platforms"]["tdx"]["receipt_document"]
    assert receipt["build_inputs"] == {"status": "not-declared"}
    entry = receipt["provenance"][0]
    signed = json.loads(entry["payload"])
    document = {
        "schema": "chutes.gpu-static-qualification",
        "version": 1,
        "purpose": "target-bound-hardware-qualification",
        "activation_eligible": False,
        "ordinary_scheduling_eligible": False,
        "capability": "gpu_per_workload_td_v1",
        "compute_type": signed["compute_type"],
        "role": signed["role"],
        "tee_type": signed["tee_type"],
        "provider": signed["provider"],
        "target_profile_id": signed["launch_environments"][0]["profile_id"],
        "guest_version": "1.12.0",
        "image": {"filename": "synthetic-gpu.qcow2", "sha256": "1" * 64},
        # The four-key static-qualification flags (diagnostics derived and recorded).
        "build_flags": {
            "debug_build": False,
            "debug_logging": False,
            "gpu_debug_console": False,
            "gpu_guest_serial_journal": False,
        },
        "source_manifest_sha256": "2" * 64,
        "build_inputs_sha256": "3" * 64,
        "launch_public_key_id": "4" * 64,
        "launch_public_key_epoch": 1,
        "platform_profile_contract": signed["platform_profile_contract"],
        "platform_profile_contract_sha256": signed["platform_profile_contract_sha256"],
        "prediction": {
            "schema_version": 4,
            "profile_contract_sha256": None,
            "platform_profile_contract_sha256": signed[
                "platform_profile_contract_sha256"
            ],
            "artifacts": {
                **signed["artifacts"],
                "image_sha256": "1" * 64,
                "kernel_sha256": "5" * 64,
                "initrd_sha256": "6" * 64,
                "cmdline_sha256": "7" * 64,
                "verity_roothash": "8" * 64,
            },
            "launch_environments": signed["launch_environments"],
            "measurements": signed["measurements"],
            "hardware_evidence": [],
        },
    }
    for path, value in edits:
        *parents, leaf = [int(k) if k.isdigit() else k for k in path.split(".")]
        target = document
        for key in parents:
            target = target[key]
        if value is MISSING:
            del target[leaf]
        else:
            target[leaf] = value
    payload = (measure.canonical(document) + b"\n").decode()
    entry.update(
        payload=payload,
        payload_sha256=digest(payload.encode()),
        schema_version=None,
        signer_key_id="synthetic-signer",
    )
    assert entry["signature"].strip()
    receipt["qualification"]["status"] = "dev-static"
    receipt["posture"]["dev_overrides_applied"] = True
    contract_digest(contract)
    return document


def gpu_platform(contract, **kwargs):
    return measure.platform_inputs(
        contract,
        "tdx",
        allow_development_platform=True,
        compute_type="gpu",
        **kwargs,
    )


@pytest.mark.parametrize("shape_index", [0, 1])
def test_gpu_static_qualification_plan_equals_signed_v4_plan(gpu_inputs, shape_index):
    _, contract, _, profile = gpu_inputs
    shape = profile["shapes"][shape_index]
    signed = gpu_plan(gpu_inputs, shape_index=shape_index)
    signed_contract_sha256 = contract["contract_sha256"]
    static_form(contract)
    original = copy.deepcopy(contract)
    static = gpu_plan(gpu_inputs, shape_index=shape_index)
    assert contract == original
    assert contract["contract_sha256"] != signed_contract_sha256
    assert static["development_platform"] is True
    assert static["toolchain"] is None
    assert static["shapes"][0]["gpu"]["profile_id"] == profile["profile_id"]
    assert static["shapes"][0]["gpu"]["shape_id"] == shape["shape_id"]
    assert static["platform_pin"]["gpu_launch_shape_id"] == shape["shape_id"]
    # Same shape, GPU block, selector, launch environment, pin and boot configuration.
    for key in ("shapes", "launch_contract", "platform_pin", "commands"):
        assert static[key] == signed[key]
    assert (
        static["provenance_base"]["boot_config"]
        == signed["provenance_base"]["boot_config"]
    )
    # The authenticated contract identity is the only difference between the plans.
    assert (
        static["provenance_base"].pop("platform_contract_sha256")
        == contract["contract_sha256"]
    )
    assert (
        signed["provenance_base"].pop("platform_contract_sha256")
        == signed_contract_sha256
    )
    assert static == signed
    measure.verify_local_tools(static, "tdx")


def test_gpu_static_qualification_projects_the_exact_signed_view(gpu_inputs):
    _, contract, _, _ = gpu_inputs
    document = static_form(contract)
    platform, view, toolchain = gpu_platform(contract)
    prediction = document["prediction"]
    assert platform is contract["platforms"]["tdx"]
    assert toolchain is None
    assert type(view) is dict
    assert view == {
        "schema_version": 4,
        "compute_type": "gpu",
        "role": "gpu",
        "tee_type": "tdx",
        "provider": "bare-metal",
        "version": document["guest_version"],
        "image": document["image"],
        "build_flags": document["build_flags"],
        "supported_management_modes": ["platform"],
        "platform_profile_contract": document["platform_profile_contract"],
        "platform_profile_contract_sha256": document[
            "platform_profile_contract_sha256"
        ],
        "artifacts": prediction["artifacts"],
        "launch_environments": prediction["launch_environments"],
        "measurements": prediction["measurements"],
    }


def test_gpu_static_qualification_requires_explicit_opt_in(gpu_inputs, capsys):
    root, contract, _, profile = gpu_inputs
    static_form(contract)
    shape = profile["shapes"][0]
    with pytest.raises(ValueError, match="explicit owner opt-in"):
        measure.prepare_plan(
            root,
            contract,
            "tdx",
            [{k: shape[k] for k in ("vcpus", "memory_mib")}],
            compute_type="gpu",
            gpu_profile_id=profile["profile_id"],
            gpu_shape_id=shape["shape_id"],
        )
    path = root / "contract.json"
    # The static form changes the signed receipt: re-seal its envelope and pin rows.
    seal(contract, root)
    path.write_text(json.dumps(contract))
    argv = [
        "--artifact-dir",
        str(root),
        "--platform-contract",
        str(path),
        "--tee-type",
        "tdx",
        "--shapes",
        f'{shape["vcpus"]}:{shape["memory_mib"]}',
        "--compute-type",
        "gpu",
        "--gpu-profile-id",
        profile["profile_id"],
        "--gpu-shape-id",
        shape["shape_id"],
        "--receipt-key",
        str(root / "receipt.pub"),
    ]
    with pytest.raises(ValueError, match="explicit owner opt-in"):
        measure.main(argv)
    assert measure.main([*argv, "--allow-development-platform"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["development_platform"] is True
    assert preview["shapes"][0]["gpu"]["shape_id"] == shape["shape_id"]


@pytest.mark.parametrize(
    "mutation",
    [
        "predicted-only",
        "hardware-qualified",
        "qualified-release",
        "no-overrides",
        "false-overrides",
        "truthy-overrides",
    ],
)
def test_gpu_static_qualification_requires_dev_static_receipt(gpu_inputs, mutation):
    _, contract, _, _ = gpu_inputs
    static_form(contract)
    receipt = contract["platforms"]["tdx"]["receipt_document"]
    if mutation in {"predicted-only", "hardware-qualified"}:
        receipt["qualification"]["status"] = mutation
    elif mutation == "qualified-release":
        receipt["qualification"]["status"] = "hardware-qualified"
        receipt["posture"]["debug"] = False
    elif mutation == "no-overrides":
        del receipt["posture"]["dev_overrides_applied"]
    elif mutation == "false-overrides":
        receipt["posture"]["dev_overrides_applied"] = False
    else:
        receipt["posture"]["dev_overrides_applied"] = 1
    contract_digest(contract)
    with pytest.raises(ValueError, match="requires a dev-static receipt"):
        gpu_plan(gpu_inputs)


@pytest.mark.parametrize(
    "mutation", ["missing", "blank", "whitespace", "null", "unsigned", "undeclared"]
)
def test_gpu_static_qualification_still_requires_signed_provenance(
    gpu_inputs, mutation
):
    _, contract, _, _ = gpu_inputs
    static_form(contract)
    receipt = contract["platforms"]["tdx"]["receipt_document"]
    entry = receipt["provenance"][0]
    if mutation == "missing":
        del entry["signature"]
    elif mutation == "unsigned":
        receipt["posture"]["unsigned_debug"] = True
    elif mutation == "undeclared":
        del receipt["posture"]["unsigned_debug"]
    else:
        entry["signature"] = {"blank": "", "whitespace": " \n", "null": None}[mutation]
    contract_digest(contract)
    with pytest.raises(
        ValueError, match="development platform requires signed provenance"
    ):
        gpu_plan(gpu_inputs)


@pytest.mark.parametrize(
    "path,value",
    [
        ("prediction.hardware_evidence", [{"gpu": "synthetic-evidence"}]),
        ("activation_eligible", True),
        ("ordinary_scheduling_eligible", True),
        ("capability", "gpu_shared_td_v1"),
        ("prediction.measurements.0.management_mode", "miner"),
        ("prediction.platform_profile_contract_sha256", "0" * 64),
        ("prediction.schema_version", 3),
        ("purpose", "release"),
        ("version", 2),
        ("version", True),
        ("prediction.schema_version", 4.0),
        ("activation_eligible", None),
        ("ordinary_scheduling_eligible", 0),
        ("prediction.hardware_evidence", None),
        ("compute_type", "cpu"),
        ("tee_type", "sev-snp"),
        ("provider", "gcp"),
        ("role", "chute"),
        ("build_flags.debug_build", True),
        ("build_flags.debug_logging", True),
        ("build_flags", {"debug_build": False}),
        # The two-key grammar without the GPU flags.
        ("build_flags", {"debug_build": False, "debug_logging": False}),
        ("build_flags.gpu_debug_console", "false"),
        ("build_flags.gpu_guest_serial_journal", None),
        ("build_flags.extra", False),
        ("prediction", []),
        ("prediction.measurements", []),
        ("prediction.measurements", ["platform"]),
        ("prediction.measurements", {"0": {"management_mode": "platform"}}),
        ("prediction.measurements.1.management_mode", MISSING),
        ("prediction.artifacts", []),
        ("prediction.launch_environments", {}),
        ("platform_profile_contract", []),
    ],
)
def test_gpu_static_qualification_rejects_inexact_document(gpu_inputs, path, value):
    _, contract, _, _ = gpu_inputs
    static_form(contract, (path, value))
    with pytest.raises(
        ValueError, match="unsupported static GPU qualification document"
    ):
        gpu_plan(gpu_inputs)


@pytest.mark.parametrize(
    ("debug_console", "serial_journal"), [(True, False), (False, True), (True, True)]
)
def test_gpu_static_qualification_view_carries_the_four_key_diagnostic_flags(
    gpu_inputs, debug_console, serial_journal
):
    """A dev-static document of a diagnostic build (derived flags recorded) is
    still a development platform the owner helper plans (dev-static is development-only).
    """

    _, contract, _, _ = gpu_inputs
    document = static_form(
        contract,
        ("build_flags.gpu_debug_console", debug_console),
        ("build_flags.gpu_guest_serial_journal", serial_journal),
    )
    platform, view, _ = gpu_platform(contract)
    assert view["build_flags"] == document["build_flags"]
    assert view["build_flags"]["gpu_debug_console"] is debug_console
    assert measure.is_development_platform(platform)


@pytest.mark.parametrize(
    "path",
    [
        "version",
        "purpose",
        "activation_eligible",
        "ordinary_scheduling_eligible",
        "capability",
        "guest_version",
        "image",
        "build_flags",
        "platform_profile_contract",
        "platform_profile_contract_sha256",
        "prediction",
        "prediction.schema_version",
        "prediction.hardware_evidence",
        "prediction.platform_profile_contract_sha256",
        "prediction.measurements",
        "prediction.artifacts",
        "prediction.launch_environments",
    ],
)
def test_gpu_static_qualification_rejects_missing_field(gpu_inputs, path):
    _, contract, _, _ = gpu_inputs
    static_form(contract, (path, MISSING))
    with pytest.raises(
        ValueError, match="unsupported static GPU qualification document"
    ):
        gpu_plan(gpu_inputs)


@pytest.mark.parametrize(
    "mutation", ["other-schema", "no-schema", "null", "list", "text"]
)
def test_static_qualification_platform_validates_the_document_itself(
    gpu_inputs, mutation
):
    _, contract, _, _ = gpu_inputs
    document = static_form(contract)
    receipt = contract["platforms"]["tdx"]["receipt_document"]
    assert measure.static_qualification_platform(document, receipt)["role"] == "gpu"
    if mutation == "other-schema":
        document["schema"] = "chutes.gpu-static-qualification.v2"
    elif mutation == "no-schema":
        del document["schema"]
    else:
        document = {"null": None, "list": [document], "text": json.dumps(document)}[
            mutation
        ]
    with pytest.raises(
        ValueError, match="unsupported static GPU qualification document"
    ):
        measure.static_qualification_platform(document, receipt)


@pytest.mark.parametrize("mutation", ["no-newline", "spaced", "unsorted"])
def test_gpu_static_qualification_payload_must_be_canonical(gpu_inputs, mutation):
    _, contract, _, _ = gpu_inputs
    document = static_form(contract)
    entry = contract["platforms"]["tdx"]["receipt_document"]["provenance"][0]
    if mutation == "no-newline":
        payload = entry["payload"].rstrip("\n")
    elif mutation == "spaced":
        payload = json.dumps(document, sort_keys=True) + "\n"
    else:
        payload = json.dumps(document, separators=(",", ":")) + "\n"
    assert json.loads(payload) == document and payload != entry["payload"]
    entry.update(payload=payload, payload_sha256=digest(payload.encode()))
    contract_digest(contract)
    with pytest.raises(ValueError, match="direct-boot provenance required"):
        gpu_plan(gpu_inputs)


@pytest.mark.parametrize(
    "edits",
    [
        [("platform_profile_contract.profiles.0.status", "active")],
        [
            ("platform_profile_contract_sha256", "0" * 64),
            ("prediction.platform_profile_contract_sha256", "0" * 64),
        ],
        [("prediction.artifacts.boot_mode", "uefi")],
        [("prediction.artifacts.root_mode", "plain")],
        [("prediction.artifacts.kernel_measurement_mode", "direct")],
    ],
    ids=["profile-contract", "both-digests", "boot-mode", "root-mode", "kernel-mode"],
)
def test_gpu_static_qualification_view_passes_existing_signed_contract_checks(
    gpu_inputs, edits
):
    _, contract, _, _ = gpu_inputs
    static_form(contract, *edits)
    with pytest.raises(ValueError, match="unsupported signed GPU platform contract"):
        gpu_plan(gpu_inputs)


@pytest.mark.parametrize("field", ["mrtd", "rtmr0"])
def test_gpu_static_qualification_pin_cannot_override_signed_measurement(
    gpu_inputs, field
):
    _, contract, _, _ = gpu_inputs
    static_form(contract)
    contract["platforms"]["tdx"]["pins"][0][field] = "changed"
    contract_digest(contract)
    with pytest.raises(ValueError, match="differs from signed provenance"):
        gpu_plan(gpu_inputs)


def test_gpu_static_qualification_is_refused_on_the_cpu_path(
    inputs, gpu_inputs, monkeypatch
):
    _, gpu_contract, _, _ = gpu_inputs
    static_form(gpu_contract)
    gpu_platform(gpu_contract)
    static = gpu_contract["platforms"]["tdx"]["receipt_document"]["provenance"][0]

    def unexpected(*_):
        raise AssertionError("the CPU path projected a static GPU qualification")

    monkeypatch.setattr(measure, "static_qualification_platform", unexpected)
    with pytest.raises(ValueError, match="digest/shape"):
        measure.platform_inputs(gpu_contract, "tdx", allow_development_platform=True)
    _, contract, _, _ = inputs(status="dev-static")
    receipt = contract["platforms"]["tdx"]["receipt_document"]
    receipt["posture"]["dev_overrides_applied"] = True
    receipt["provenance"][0].update(
        {k: static[k] for k in ("payload", "payload_sha256", "schema_version")}
    )
    contract_digest(contract)
    with pytest.raises(ValueError, match="direct-boot provenance required"):
        measure.platform_inputs(contract, "tdx", allow_development_platform=True)


# --- the helper verifies the served platform contract -------------------------

VERIFIER_CHECKS = (
    "receipt_digest",
    "receipt_provenance_signature",
    "receipt_reproduction_signature",
    "receipt_qualification_signature",
    "receipt_l0_signature",
    "receipt_envelope_signature",
    "receipt_transparency",
    "receipt_posture",
)


def verify(contract, root, tee="tdx", **kwargs):
    kwargs.setdefault("receipt_key", root / "receipt.pub")
    return measure.verify_platform_contract(contract, tee, **kwargs)


def cli(root, contract, *extra, tee="tdx", shapes="2:8192"):
    path = root / "contract.json"
    path.write_text(json.dumps(contract))
    return [
        "--artifact-dir",
        str(root),
        "--platform-contract",
        str(path),
        "--tee-type",
        tee,
        "--shapes",
        shapes,
        "--receipt-key",
        str(root / "receipt.pub"),
        *extra,
    ]


def verifier_result(**states):
    checks = {name: "passed" for name in VERIFIER_CHECKS}
    checks.update(states)
    return {"passed": True, "checks": checks, "checkpoint": None}


def stub_verifier(monkeypatch, *, result=None, error=None, version="0.2.0"):
    """The chutes-attest surface the tool uses, at its minimum version 0.2.0: ``__version__`` and a
    recording ``verify_receipt`` stub."""
    import chutes_attest
    from chutes_attest import receipt as receipt_module

    monkeypatch.setattr(chutes_attest, "__version__", version, raising=False)
    calls = []

    def verify_receipt(receipt, **kwargs):
        calls.append((receipt, kwargs))
        if error is not None:
            raise error
        return verifier_result() if result is None else result

    monkeypatch.setattr(receipt_module, "verify_receipt", verify_receipt)
    return calls


def qualified(inputs, **kwargs):
    """A hardware-qualified, posture-clean contract with a declared toolchain and an L0."""
    kwargs.setdefault("l0", True)
    root, contract, _, _ = inputs(status="hardware-qualified", declared=True, **kwargs)
    return root, contract


def trust(root, **extra):
    values = {
        "provenance_key": root / "provenance.pub",
        "l0_publisher_keys": root / "l0-publisher-keys.json",
    }
    values.update(extra)
    return values


def forbid_plan(monkeypatch):
    planned = []
    monkeypatch.setattr(
        measure, "prepare_plan", lambda *args, **kwargs: planned.append(args)
    )
    return planned


def test_envelope_v2_message_covers_the_transparency_block():
    message = measure.receipt_envelope_message("a" * 64, CREATED_AT, MODE_NONE)
    block = digest(measure.canonical(MODE_NONE) + b"\n")
    assert message == ("a" * 64 + CREATED_AT + "\n" + block).encode("ascii")
    other = measure.receipt_envelope_message(
        "a" * 64, CREATED_AT, {"mode": "chain", "entries": []}
    )
    assert other != message


def test_contract_without_envelope_is_refused(inputs, monkeypatch):
    root, contract, _, _ = inputs()
    del contract["platforms"]["tdx"]["receipt_envelope"]
    contract_digest(contract)
    with pytest.raises(ValueError, match="no verifiable receipt envelope"):
        verify(contract, root, allow_development_platform=True)
    planned = forbid_plan(monkeypatch)
    with pytest.raises(ValueError, match="no verifiable receipt envelope"):
        measure.main(cli(root, contract, "--allow-development-platform"))
    assert planned == []


def test_contract_signed_by_another_key_is_refused(inputs):
    root, contract, _, _ = inputs()
    sign_envelope(contract["platforms"]["tdx"], Ed25519PrivateKey.generate())
    contract_digest(contract)
    with pytest.raises(ValueError, match="untrusted signer"):
        verify(contract, root, allow_development_platform=True)


def _flip(value):
    """A one-character change that keeps the value's alphabet (hex, base64, text)."""
    head = "B" if value[0] == "A" else "A"
    return head + value[1:]


@pytest.mark.parametrize(
    "target,reason",
    [
        ("body", "receipt_digest"),
        ("pin", "served pin is not in the signed receipt"),
        ("signature", "receipt_envelope_signature"),
        ("created_at", "receipt_envelope_signature"),
        ("key_id", "untrusted signer"),
        ("transparency", "receipt_envelope_signature"),
    ],
)
def test_one_byte_tampering_is_refused_with_its_reason(inputs, target, reason):
    root, contract, _, _ = inputs()
    platform = contract["platforms"]["tdx"]
    envelope = platform["receipt_envelope"]
    if target == "body":
        platform["receipt_document"]["channel"] = "dev-tesu"
    elif target == "pin":
        platform["pins"][0]["mrtd"] = "b" + platform["pins"][0]["mrtd"][1:]
    elif target == "signature":
        signature = envelope["receipt_signature"]
        signature["signature"] = _flip(signature["signature"])
    elif target == "created_at":
        envelope["created_at"] = CREATED_AT.replace("000000Z", "000001Z")
    elif target == "key_id":
        signature = envelope["receipt_signature"]
        signature["key_id"] = signature["key_id"][:-1] + (
            "0" if signature["key_id"][-1] != "0" else "1"
        )
    else:
        envelope["transparency"] = {"mode": "nonf", "entries": []}
    # Re-hash the contract so each case reaches the check it targets.
    contract_digest(contract)
    with pytest.raises(ValueError) as refused:
        verify(contract, root, allow_development_platform=True)
    assert reason in str(refused.value)
    assert "digest/shape mismatch" not in str(refused.value)


def test_v1_envelope_is_refused(inputs, monkeypatch):
    calls = stub_verifier(monkeypatch)
    for root, contract, kwargs in (
        (*inputs()[:2], {"allow_development_platform": True}),
        (*qualified(inputs), {}),
    ):
        platform = contract["platforms"]["tdx"]
        sign_envelope(platform, receipt_key(root), v1=True)
        contract_digest(contract)
        assert "version" not in platform["receipt_envelope"]["receipt_signature"]
        for relax in (True, False):
            with pytest.raises(ValueError, match="no verifiable receipt envelope"):
                verify(
                    contract,
                    root,
                    require_transparency=not relax,
                    **trust(root),
                    **kwargs,
                )
    assert calls == []
    root, contract = qualified(inputs)
    with pytest.raises(SystemExit) as exited:
        measure.main(cli(root, contract, "--accept-receipt-envelope-v1"))
    assert exited.value.code == 2  # not an option: argparse refuses it


def test_served_pin_absent_from_signed_expected_measurements_is_refused(inputs):
    root, contract, _, _ = inputs()
    platform = contract["platforms"]["tdx"]
    platform["receipt_document"]["expected_measurements"][0]["name"] = "renamed"
    sign_envelope(platform, receipt_key(root))
    contract_digest(contract)
    with pytest.raises(ValueError, match="served pin is not in the signed receipt"):
        verify(contract, root, allow_development_platform=True)


def test_flipped_served_debug_flag_is_refused(inputs):
    root, contract = qualified(inputs)
    platform = contract["platforms"]["tdx"]
    assert platform["receipt_document"]["posture"]["debug"] is False
    platform["pins"][0][
        "debug"
    ] = True  # served only; the signed posture says non-debug
    contract_digest(contract)
    with pytest.raises(ValueError, match="without a signed debug posture"):
        verify(contract, root, allow_development_platform=True, **trust(root))


# --- the signed receipt identity is bound to the contract's labels -------

OTHER_IDENTITY = {
    "channel": "stable",
    "release_id": "another-release",
    "tee_type": "sev-snp",
    "compute_type": "gpu",
}


@pytest.mark.parametrize(
    "target,field",
    [
        ("contract_channel", "channel"),
        ("source_release_id", "release_id"),
        ("no_source_release_id", "release_id"),
        ("signed_channel", "channel"),
        ("signed_release_id", "release_id"),
        ("signed_tee_type", "tee_type"),
        ("signed_compute_type", "compute_type"),
        ("receipt_without_compute_type", "compute_type"),
    ],
)
def test_receipt_of_another_release_identity_is_refused(
    inputs, monkeypatch, target, field
):
    """A genuine receipt of another channel/release/TEE/compute type never passes."""
    root, contract, _, _ = inputs()
    platform = contract["platforms"]["tdx"]
    receipt = platform["receipt_document"]
    if target == "contract_channel":
        contract["channel"] = "stable"  # unsigned label; the receipt is for dev-test
    elif target == "source_release_id":
        platform["source_release_id"] = OTHER_IDENTITY["release_id"]
    elif target == "no_source_release_id":
        del platform["source_release_id"]
    else:
        # Validly signed by the owner's receipt key: envelope and digest both hold.
        if target == "receipt_without_compute_type":
            del receipt["compute_type"]
        else:
            receipt[field] = OTHER_IDENTITY[field]
        sign_envelope(platform, receipt_key(root))
    contract_digest(contract)
    with pytest.raises(ValueError) as refused:
        verify(contract, root, allow_development_platform=True)
    message = str(refused.value)
    assert "(receipt_identity_binding)" in message
    assert f"the signed receipt's {field} " in message
    assert "digest/shape mismatch" not in message
    if target == "contract_channel":
        # Otherwise the plan would write the unsigned label into provenance.
        planned = forbid_plan(monkeypatch)
        with pytest.raises(ValueError, match="receipt_identity_binding"):
            measure.main(cli(root, contract, "--allow-development-platform"))
        assert planned == []


def test_full_path_refuses_another_channels_receipt_before_chutes_attest(
    inputs, monkeypatch
):
    root, contract = qualified(inputs)
    calls = stub_verifier(monkeypatch)
    assert contract["platforms"]["tdx"]["receipt_document"]["channel"] == "dev-test"
    contract["channel"] = "stable"
    contract_digest(contract)
    with pytest.raises(ValueError, match="receipt_identity_binding"):
        verify(contract, root, require_transparency=False, **trust(root))
    planned = forbid_plan(monkeypatch)
    with pytest.raises(ValueError, match="receipt_identity_binding"):
        measure.main(
            cli(
                root,
                contract,
                "--provenance-key",
                str(root / "provenance.pub"),
                "--l0-publisher-keys",
                str(root / "l0-publisher-keys.json"),
                "--allow-receipt-without-transparency",
            )
        )
    assert planned == [] and calls == []


def test_summary_names_the_signed_release_and_channel(inputs, capsys):
    root, contract, _, _ = inputs()
    checks = verify(contract, root, allow_development_platform=True)
    assert checks["receipt_identity_binding"] == "passed"
    assert measure.main(cli(root, contract, "--allow-development-platform")) == 0
    summary = capsys.readouterr().err
    assert "for release 'owner-test-release-tdx' on channel 'dev-test'" in summary
    assert "envelope, digest, release identity and 1 served pin(s) verified" in summary


def test_a_failed_prediction_shows_the_predictors_own_message(inputs, monkeypatch, capsys):
    root, contract, _, _ = inputs()
    monkeypatch.setattr(measure, "verify_local_tools", lambda _plan, _tee: None)
    monkeypatch.setattr(
        measure.subprocess, "run",
        lambda *_args, **_options: SimpleNamespace(returncode=1, stdout="", stderr="no container engine"),
    )
    with pytest.raises(SystemExit, match="the predictor failed for 2 vCPUs and 8192 MiB"):
        measure.main([*cli(root, contract, "--allow-development-platform"), "--execute"])
    assert "no container engine" in capsys.readouterr().err
    assert not (root / "provenance.json").exists()


def test_hardware_qualified_contract_requires_full_receipt_verification(
    inputs, monkeypatch
):
    root, contract = qualified(inputs)
    platform = contract["platforms"]["tdx"]
    calls = stub_verifier(monkeypatch)
    with pytest.raises(ValueError, match="--provenance-key"):
        verify(contract, root, l0_publisher_keys=root / "l0-publisher-keys.json")
    assert calls == []
    checks = verify(contract, root, **trust(root))
    assert checks["full_receipt_verification"] == "passed"
    assert set(checks.values()) == {"passed"}
    ((receipt, kwargs),) = calls
    assert receipt == {
        "receipt_id": platform["receipt_id"],
        "document": platform["receipt_document"],
        **platform["receipt_envelope"],
    }
    assert kwargs == {
        "provenance_pubkey": root / "provenance.pub",
        "receipt_pubkey": root / "receipt.pub",
        "l0_publisher_registry": root / "l0-publisher-keys.json",
        "transparency_checkpoint": None,
        "transparency_entries": None,
        "cosign_binary": "cosign",
        "require_transparency": True,
    }
    assert "accept_envelope_v1" not in kwargs
    verify(contract, root, require_transparency=False, **trust(root))
    assert calls[-1][1]["require_transparency"] is False
    for result in (
        verifier_result(receipt_posture="skipped"),
        {**verifier_result(), "passed": False},
        {},
    ):
        stub_verifier(monkeypatch, result=result)
        with pytest.raises(ValueError):
            verify(contract, root, **trust(root))


def test_posture_clean_predicted_only_uses_full_path_with_provenance_key(
    inputs, monkeypatch
):
    root, contract, _, _ = inputs(
        status="predicted-only", debug=False, declared=True, l0=True
    )
    calls = stub_verifier(monkeypatch)
    development = verify(contract, root, allow_development_platform=True)
    assert development["full_receipt_verification"] == "skipped" and calls == []
    full = verify(contract, root, allow_development_platform=True, **trust(root))
    assert full["full_receipt_verification"] == "passed" and len(calls) == 1


def test_development_contract_is_envelope_bound_under_opt_in(
    inputs, monkeypatch, capsys
):
    root, contract, _, _ = inputs()  # predicted-only, debug: a development receipt
    calls = stub_verifier(monkeypatch, error=AssertionError("chutes-attest was called"))
    # Trust inputs are unused on the development path: even absent files are never read.
    argv = cli(
        root,
        contract,
        "--l0-publisher-keys",
        str(root / "absent-registry.json"),
        "--transparency-checkpoint",
        str(root / "absent-checkpoint.json"),
        "--transparency-entries",
        str(root / "absent-entries.json"),
    )
    with pytest.raises(ValueError, match="explicit owner opt-in"):
        measure.main(argv)
    assert measure.main([*argv, "--allow-development-platform"]) == 0
    captured = capsys.readouterr()
    assert (
        "L0 publication and transparency not verified (development path)"
        in captured.err
    )
    direct = measure.prepare_plan(
        root,
        contract,
        "tdx",
        measure.parse_shapes("2:8192"),
        allow_development_platform=True,
    )
    assert json.loads(captured.out) == json.loads(json.dumps(direct))
    assert calls == []


def test_missing_cryptography_is_refused_before_any_plan(inputs, monkeypatch):
    root, contract, _, _ = inputs()
    argv = cli(root, contract, "--allow-development-platform")
    for name in [name for name in sys.modules if name.split(".")[0] == "cryptography"]:
        monkeypatch.setitem(sys.modules, name, None)
    planned = forbid_plan(monkeypatch)
    with pytest.raises(ValueError, match="needs the 'cryptography' package"):
        measure.main(argv)
    assert planned == []


@pytest.mark.parametrize("case", ["missing", "old", "versionless"])
def test_missing_or_old_chutes_attest_is_refused(inputs, monkeypatch, case):
    import types

    root, contract = qualified(inputs)
    if case == "missing":
        monkeypatch.setitem(sys.modules, "chutes_attest", None)
    else:
        stub = types.ModuleType("chutes_attest")
        if case == "old":
            stub.__version__ = "0.1.0"
        monkeypatch.setitem(sys.modules, "chutes_attest", stub)
    planned = forbid_plan(monkeypatch)
    with pytest.raises(ValueError, match=r"chutes-attest >= 0\.2\.0 is required"):
        measure.main(
            cli(
                root,
                contract,
                "--provenance-key",
                str(root / "provenance.pub"),
                "--l0-publisher-keys",
                str(root / "l0-publisher-keys.json"),
            )
        )
    assert planned == []


def test_full_path_requires_l0_publisher_registry(inputs, monkeypatch):
    root, contract = qualified(inputs)
    calls = stub_verifier(monkeypatch)
    with pytest.raises(ValueError, match="--l0-publisher-keys PATH"):
        verify(contract, root, provenance_key=root / "provenance.pub")
    with pytest.raises(ValueError, match="is not a regular file"):
        verify(contract, root, **trust(root, l0_publisher_keys=root / "absent.json"))
    assert calls == []
    verify(contract, root, **trust(root))
    registry = calls[0][1]["l0_publisher_registry"]
    assert registry == root / "l0-publisher-keys.json"  # the path, never parsed JSON


TRUST_FILES = (
    "receipt_key",
    "provenance_key",
    "l0_publisher_keys",
    "transparency_checkpoint",
    "transparency_entries",
)


@pytest.mark.parametrize("option", TRUST_FILES)
def test_trust_input_files_must_be_regular_files(inputs, monkeypatch, option):
    """Every trust input is a regular file, never a symlink."""
    root, contract = qualified(inputs)
    calls = stub_verifier(monkeypatch)
    (root / "checkpoint.json").write_text(json.dumps(_chain_row(1, "a" * 64, None)))
    (root / "entries.json").write_text(
        json.dumps([_chain_row(1, "a" * 64, None, "c" * 64)])
    )
    real = {
        "receipt_key": root / "receipt.pub",
        "provenance_key": root / "provenance.pub",
        "l0_publisher_keys": root / "l0-publisher-keys.json",
        "transparency_checkpoint": root / "checkpoint.json",
        "transparency_entries": root / "entries.json",
    }
    link = root / f"linked-{option}"
    link.symlink_to(real[option])
    flag = "--" + option.replace("_", "-")
    for candidate in (link, root / f"absent-{option}", root):
        with pytest.raises(ValueError) as refused:
            verify(
                contract,
                root,
                require_transparency=False,
                **{**trust(root), option: candidate},
            )
        assert str(refused.value) == f"{flag} {candidate} is not a regular file"
    assert calls == []
    # The regular file itself passes (positive control).
    verify(contract, root, require_transparency=False, **{**trust(root), **real})
    assert len(calls) == 1


def test_symlinked_receipt_key_is_refused_on_the_development_path(inputs):
    root, contract, _, _ = inputs()
    link = root / "linked-receipt.pub"
    link.symlink_to(root / "receipt.pub")
    with pytest.raises(ValueError, match="--receipt-key .* is not a regular file"):
        verify(contract, root, receipt_key=link, allow_development_platform=True)
    assert verify(contract, root, allow_development_platform=True)


def test_l0_null_receipt_is_refused_on_the_full_path(inputs, monkeypatch):
    root, contract = qualified(inputs)
    platform = contract["platforms"]["tdx"]
    calls = stub_verifier(monkeypatch)
    # A stub result reporting the L0 check skipped is refused for an l0-bearing receipt.
    stub_verifier(monkeypatch, result=verifier_result(receipt_l0_signature="skipped"))
    with pytest.raises(ValueError, match="receipt_l0_signature"):
        verify(contract, root, **trust(root))
    calls = stub_verifier(monkeypatch)
    platform["receipt_document"]["l0"] = None
    sign_envelope(platform, receipt_key(root))
    contract_digest(contract)
    for extra in ({}, {"l0_publisher_keys": root / "l0-publisher-keys.json"}):
        with pytest.raises(ValueError, match="carries no L0 publication"):
            verify(contract, root, provenance_key=root / "provenance.pub", **extra)
    assert calls == []


def _chain_row(index, entry, previous, receipt_id=None):
    row = {
        "log_index": index,
        "entry_sha256": entry,
        "checkpoint_signature": "c2lnbmF0dXJl",
        "key_id": "b" * 64,
    }
    if receipt_id is not None:
        row.update(receipt_id=receipt_id, previous_entry_sha256=previous)
    return row


def test_transparency_files_are_loaded_by_chutes_attest_and_forwarded(
    inputs, monkeypatch
):
    from chutes_attest import receipt as receipt_module

    root, contract = qualified(inputs)
    calls = stub_verifier(monkeypatch)
    checkpoint = root / "checkpoint.json"
    checkpoint.write_text(json.dumps(_chain_row(1, "a" * 64, None)))
    entries = root / "entries.json"
    entries.write_text(json.dumps([_chain_row(1, "a" * 64, None, "c" * 64)]))
    verify(
        contract,
        root,
        **trust(root, transparency_checkpoint=checkpoint, transparency_entries=entries),
    )
    ((_, kwargs),) = calls
    assert kwargs["transparency_checkpoint"] == (
        receipt_module.load_transparency_checkpoint(checkpoint)
    )
    assert kwargs["transparency_entries"] == (
        receipt_module.load_transparency_entries(entries)
    )
    oversized = root / "oversized.json"
    oversized.write_bytes(b" " * (4 * 1024 * 1024 + 1))
    duplicated = root / "duplicated.json"
    row = _chain_row(1, "a" * 64, None, "c" * 64)
    duplicated.write_text(json.dumps([row, row]))
    for bad in (oversized, duplicated):
        with pytest.raises(ValueError, match="transparency input refused"):
            verify(contract, root, **trust(root, transparency_entries=bad))
    assert len(calls) == 1


def test_transparency_refusal_is_actionable(inputs, monkeypatch):
    from chutes_attest.receipt import ReceiptVerificationError

    root, contract = qualified(inputs)
    stub_verifier(
        monkeypatch,
        error=ReceiptVerificationError(
            "receipt_transparency: missing or forked consistency link"
        ),
    )
    with pytest.raises(ValueError) as refused:
        verify(contract, root, **trust(root))
    message = str(refused.value)
    assert message.startswith(
        "receipt_transparency: missing or forked consistency link"
    )
    for option in (
        "--transparency-entries",
        "--transparency-checkpoint",
        "--allow-receipt-without-transparency",
    ):
        assert option in message
    planned = forbid_plan(monkeypatch)
    with pytest.raises(ValueError, match="--transparency-entries"):
        measure.main(
            cli(
                root,
                contract,
                "--provenance-key",
                str(root / "provenance.pub"),
                "--l0-publisher-keys",
                str(root / "l0-publisher-keys.json"),
            )
        )
    assert planned == []


def test_transparency_skip_needs_the_explicit_relaxation(inputs, monkeypatch, capsys):
    root, contract = qualified(inputs)
    calls = stub_verifier(monkeypatch, result=verifier_result(receipt_transparency="skipped"))
    with pytest.raises(ValueError, match="transparency was not verified"):
        verify(contract, root, **trust(root))
    checks = verify(contract, root, require_transparency=False, **trust(root))
    assert checks["receipt_transparency"] == "skipped"
    assert calls[-1][1]["require_transparency"] is False
    argv = cli(
        root,
        contract,
        "--provenance-key",
        str(root / "provenance.pub"),
        "--l0-publisher-keys",
        str(root / "l0-publisher-keys.json"),
        "--allow-receipt-without-transparency",
    )
    assert measure.main(argv) == 0
    summary = capsys.readouterr().err
    assert "full receipt verification passed" in summary
    assert "owner-test-l0-publisher epoch 1 generation 7" in summary
    assert "--allow-receipt-without-transparency" in summary


# --- the tree's real chutes-attest verify_receipt -----------------------------------------


def real_verifier_contract(root, launch, *, channel="stable", transparency=None):
    """A hardware-qualified receipt both the helper and chutes-attest's verifier accept."""
    image = digest(b"real-verifier-platform-image")
    values = {
        "mrtd": "A" * 96,
        "boot_rtmrs": {f"RTMR{i}": str(i) * 96 for i in range(4)},
        "runtime_rtmrs": {f"RTMR{i}": str(i + 4) * 96 for i in range(4)},
    }
    name = "real-2vcpu-8g"
    provenance = {
        "schema_version": 2,
        "image": {"sha256": image},
        "role": "chute",
        "tee_type": "tdx",
        "provider": "bare-metal",
        "version": "real-1",
        "build_flags": {"debug_build": False},
        "launch_contract": launch,
        "required_profiles": [{"id": "2vcpu-8g", "vcpus": 2, "memory_mib": 8192}],
        "measurements": [
            {
                "name": name,
                "profile_id": "2vcpu-8g",
                "vcpus": 2,
                "memory_mib": 8192,
                "values": values,
            }
        ],
    }
    payload = (measure.canonical(provenance) + b"\n").decode()
    payload_sha256 = digest(payload.encode())
    toolchain = {
        "qemu": {
            "binary_sha256": launch["qemu_binary_sha256"],
            "package_version": launch["qemu_package_version"],
            "reproduced": False,
        },
        "firmware": {"sha256": launch["firmware_sha256"], "reproduced": False},
    }
    built = {
        artifact: digest(artifact.encode())
        for artifact in (
            "qcow2",
            "kernel",
            "initrd",
            "cmdline",
            "rootfs_manifest",
            "verity_roothash",
            "provenance",
            "predicted_measurements",
        )
    }
    built.update(qcow2=image, provenance=payload_sha256)
    record = {
        "schema": "chutes.build-record.v1",
        "version": 1,
        "builder_id": "builder-a",
        "environment_digest": digest(b"environment"),
        "built_at": "2026-09-20T00:00:00Z",
        "source": {"source_manifest_sha256": digest(b"source")},
        "build_inputs": {"toolchain": toolchain},
        "binding": {"source_manifest_sha256": digest(b"source")},
        "artifacts": built,
        "dev_overlays_applied": False,
    }
    builders = [
        {
            **{
                key: row[key]
                for key in ("builder_id", "environment_digest", "built_at")
            },
            "record": row,
        }
        for row in (record, {**copy.deepcopy(record), "builder_id": "builder-b"})
    ]
    reproduction = {
        "schema": "chutes.build-reproduction.v1",
        "version": 1,
        "builders": builders,
        "binding": record["binding"],
        "compared_artifacts": sorted(built),
        "matched": True,
        "dev_overlays_applied": False,
    }
    reproduction_payload = (measure.canonical(reproduction) + b"\n").decode()
    capture = {
        "measurement_name": name,
        "status": "hardware-captured",
        **{
            field: digest(field.encode())
            for field in (
                "quote_sha256",
                "ccel_sha256",
                "ccel_replay_sha256",
                "capture_signer_spki_sha256",
            )
        },
        "verifier": {
            "tool": "dcap-qvl",
            "version": "0.5.3",
            "collateral_sha256": digest(b"collateral"),
        },
        # The binding chutes-attest recomputes from the receipt (measurement_values_sha256 is
        # added once the pin exists), and the signature.
        "image_sha256": image,
        "capture_signature": "capture signer signature",
    }
    bundle = {
        "schema": "chutes.qualification-bundle.v1",
        "version": 1,
        "dev_overlays_applied": False,
        "records": [capture],
    }
    bundle_payload = (measure.canonical(bundle) + b"\n").decode()
    pin = {
        "name": name,
        "image_sha256": image,
        "profile_id": "2vcpu-8g",
        "vcpus": 2,
        "memory_mib": 8192,
        "tee_type": "tdx",
        "provider": "bare-metal",
        "config_fingerprint": "e" * 64,
        "debug": False,
        "mrtd": values["mrtd"],
        "rtmr0": values["boot_rtmrs"]["RTMR0"],
        "rtmr1": values["boot_rtmrs"]["RTMR1"],
        "rtmr2": values["boot_rtmrs"]["RTMR2"],
        "boot_rtmr3": values["boot_rtmrs"]["RTMR3"],
        "runtime_rtmr3": values["runtime_rtmrs"]["RTMR3"],
    }
    capture_values = {
        "name": name,
        "tee_type": "tdx",
        "provider": "bare-metal",
        **{
            field: pin.get(field)
            for field in (
                "mrtd",
                "rtmr0",
                "rtmr1",
                "rtmr2",
                "boot_rtmr3",
                "runtime_rtmr3",
                "measurement",
                "policy",
                "min_tcb",
                "expected_vmpl",
                "processor_model",
                "id_key_digest",
                "vtpm_pcrs",
                "vtpm_security_flags",
            )
        },
    }
    capture["measurement_values_sha256"] = digest(
        measure.canonical(capture_values) + b"\n"
    )
    bundle["records"] = [capture]
    bundle_payload = (measure.canonical(bundle) + b"\n").decode()
    l0, registry = synthetic_l0(root, tee="tdx", channel=channel)
    body = {
        "schema": "chutes.release-receipt.v1",
        "version": 1,
        "release_id": "real-release",
        "channel": channel,
        "tee_type": "tdx",
        "compute_type": "cpu",
        "supersedes_receipt_id": None,
        "source": {
            "status": "declared",
            "records": [{"role": "chute", **record["source"]}],
        },
        "build_inputs": {
            "status": "declared",
            "records": [{"role": "chute", **record["build_inputs"]}],
        },
        "artifacts": [
            {
                "role": "chute",
                "sha256": image,
                "version": "real-1",
                "url": "https://objects.example/real.qcow2",
                "debug": False,
                "kernel_sha256": None,
                "initrd_sha256": None,
                "cmdline_sha256": None,
                "verity_roothash": None,
                "rootfs_manifest_sha256": None,
            }
        ],
        "l0": l0,
        "launch_profiles": [
            {
                "measurement_name": name,
                "role": "chute",
                "profile_id": "2vcpu-8g",
                "shape_id": None,
                "gpu_count": 0,
                "expected_gpus": [],
                "vcpus": 2,
                "memory_mib": 8192,
            }
        ],
        "expected_measurements": [
            {
                "role": "chute",
                "name": name,
                "image_sha256": image,
                "origin": "hardware-captured",
                "reproduced": True,
                **{field: pin.get(field) for field in measure.SIGNED_PIN_FIELDS},
            }
        ],
        "provenance": [
            {
                "role": "chute",
                "payload": payload,
                "signature": "detached-provenance-signature",
                "payload_sha256": payload_sha256,
            }
        ],
        # The guest is reproduced, the L0 is not: the aggregate claim is false.
        "reproduction": {
            "matched": False,
            "records": [
                {
                    "role": "chute",
                    "payload": reproduction_payload,
                    "signature": "detached-reproduction-signature",
                    "record_sha256": digest(reproduction_payload.encode()),
                    "builders": builders,
                    "matched": True,
                    "compared_artifacts": sorted(built),
                }
            ],
        },
        "qualification": {
            "status": "hardware-qualified",
            "bundles": [
                {
                    "role": "chute",
                    "payload": bundle_payload,
                    "signature": "detached-qualification-signature",
                    "bundle_sha256": digest(bundle_payload.encode()),
                }
            ],
            "records": [{"role": "chute", **capture}],
        },
        "posture": {
            "debug": False,
            "rc": False,
            "dev_overrides_applied": False,
            "unsigned_debug": False,
        },
    }
    contract = {
        "schema": "chutes.vm-platform-contract.v1",
        "version": 1,
        "channel": channel,
        "platforms": {
            "tdx": {
                "source_release_id": body["release_id"],
                "receipt_document": body,
                "pins": [pin],
            }
        },
    }
    sign_envelope(
        contract["platforms"]["tdx"], receipt_key(root), transparency=transparency
    )
    contract_digest(contract)
    return contract, registry


def record_real_verifier(monkeypatch):
    """The real ``verify_receipt`` of this tree's chutes-attest; calls are recorded and passed
    through unchanged."""
    import inspect

    import chutes_attest
    from chutes_attest import receipt as receipt_module

    real = receipt_module.verify_receipt
    module_path = Path(receipt_module.__file__).resolve()
    attest_root = (ROOT / "src" / "chutes-attest" / "chutes_attest").resolve()
    assert module_path.is_relative_to(attest_root), module_path
    assert isinstance(chutes_attest.__version__, str)
    assert "require_transparency" in inspect.signature(real).parameters
    calls = []

    def recording(receipt, **kwargs):
        calls.append(kwargs)
        return real(receipt, **kwargs)

    monkeypatch.setattr(receipt_module, "verify_receipt", recording)
    return calls


def _chain(root, receipt_id):
    """A synthetic index-1 entry and the receipt's own entry at index 2: the first entry is the
    SHA-256 of its receipt id, each later one the SHA-256 of the previous entry and its receipt
    id."""
    key = receipt_key(root)
    first_id = digest(b"an earlier platform receipt")
    first = digest(first_id.encode("ascii"))
    own = digest((first + receipt_id).encode("ascii"))

    def sign(index, entry):
        document = {"log_index": index, "entry_sha256": entry}
        return b64(key.sign(measure.canonical(document) + b"\n"))

    transparency = {
        "mode": "chain",
        "entries": [
            {
                "subject_sha256": receipt_id,
                "log_id": key_id(key),
                "log_index": 2,
                "entry_sha256": own,
                "previous_entry_sha256": first,
                "checkpoint_signature": sign(2, own),
            }
        ],
    }
    checkpoint = {
        "log_index": 1,
        "entry_sha256": first,
        "checkpoint_signature": sign(1, first),
        "key_id": key_id(key),
    }
    entries = [{**checkpoint, "receipt_id": first_id, "previous_entry_sha256": None}]
    return transparency, checkpoint, entries


def test_full_path_real_verifier_checks_l0_publication_and_chain(
    inputs, monkeypatch, capsys
):
    root, _, tools, launch = inputs(status="hardware-qualified", declared=True)
    cosign = root / "cosign"
    cosign.write_text("#!/bin/sh\nexit 0\n")  # detached record signatures: accepted
    cosign.chmod(0o755)
    from cryptography.hazmat.primitives import serialization as _serialization
    from cryptography.hazmat.primitives.asymmetric import ec as _ec

    # A real P-256 public key (cosign is stubbed): the verifier reads its SPKI.
    (root / "provenance.pub").write_bytes(
        _ec.generate_private_key(_ec.SECP256R1())
        .public_key()
        .public_bytes(
            _serialization.Encoding.PEM,
            _serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    contract, registry = real_verifier_contract(root, launch)
    calls = record_real_verifier(monkeypatch)
    options = trust(root, cosign=str(cosign))

    # Mode none: accepted only with the explicit relaxation.
    checks = verify(contract, root, require_transparency=False, **options)
    assert checks["receipt_l0_signature"] == "passed"
    assert checks["receipt_provenance_signature"] == "passed"
    assert checks["receipt_transparency"] == "skipped"
    with pytest.raises(ValueError, match="--allow-receipt-without-transparency"):
        verify(contract, root, **options)
    argv = cli(
        root,
        contract,
        "--provenance-key",
        str(root / "provenance.pub"),
        "--l0-publisher-keys",
        str(registry),
        "--cosign",
        str(cosign),
        "--allow-receipt-without-transparency",
    )
    assert measure.main(argv) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["development_platform"] is False
    assert "L0 publisher owner-test-l0-publisher epoch 1 generation 7" in captured.err

    # No registry: refused before the verifier is called.
    before = len(calls)
    with pytest.raises(ValueError, match="--l0-publisher-keys PATH"):
        verify(
            contract,
            root,
            provenance_key=root / "provenance.pub",
            cosign=str(cosign),
            require_transparency=False,
        )
    assert len(calls) == before

    # A registry mapping the same key id/epoch to another public key.
    rogue = json.loads(registry.read_text())
    rogue["keys"][0]["public_key"] = b64(
        Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    )
    rogue_path = root / "rogue-registry.json"
    rogue_path.write_text(json.dumps(rogue))
    with pytest.raises(ValueError, match="receipt_l0_signature"):
        verify(
            contract,
            root,
            require_transparency=False,
            **trust(root, cosign=str(cosign), l0_publisher_keys=rogue_path),
        )

    # Chain mode: own entry at index 2 after a synthetic index-1 entry.
    platform = contract["platforms"]["tdx"]
    transparency, checkpoint, entries = _chain(root, platform["receipt_id"])
    sign_envelope(platform, receipt_key(root), transparency=transparency)
    contract_digest(contract)
    with pytest.raises(ValueError) as refused:
        verify(contract, root, **options)
    assert "missing or forked consistency link" in str(refused.value)
    assert "--transparency-entries" in str(refused.value)
    entries_path = root / "chain-entries.json"
    entries_path.write_text(json.dumps(entries))
    checks = verify(contract, root, transparency_entries=entries_path, **options)
    assert checks["receipt_transparency"] == "passed"
    checkpoint_path = root / "chain-checkpoint.json"
    checkpoint_path.write_text(json.dumps(checkpoint))
    checks = verify(contract, root, transparency_checkpoint=checkpoint_path, **options)
    assert checks["receipt_transparency"] == "passed"
    assert all(call["l0_publisher_registry"] for call in calls)


def test_the_signed_pin_fields_are_those_of_chutes_attest():
    """Both bind a served pin to its signed row on the same fields."""
    from chutes_attest.receipt import SIGNED_PIN_FIELDS

    assert measure.SIGNED_PIN_FIELDS == SIGNED_PIN_FIELDS
