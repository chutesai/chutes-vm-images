"""One declaration rule for every boot-chain build output (firmware, kernel, platform tables).

Each output is declared only from two equal build records signed by two distinct keys of a
``chutes.release-builder-keys.v1`` registry; a record's ``inputs_sha256`` is its lock's canonical
digest without the declaration fields, so a declared lock still matches its records. The registry
here is synthetic; cosign is mandatory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "guest-tools/scripts"))
import reproduction_contract as contract  # noqa: E402
from builder_keys_testkit import (  # noqa: E402
    CosignKey,
    cosign_environment,
    write_registry,
)


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    directory = tmp_path_factory.mktemp("builder-keys")
    return {name: CosignKey(directory, name) for name in ("alpha", "beta", "gamma")}


@pytest.fixture(autouse=True)
def _cosign_on_path(monkeypatch):
    monkeypatch.setenv("PATH", cosign_environment()["PATH"])
    monkeypatch.setenv("COSIGN_PASSWORD", "")


@pytest.fixture
def registry(keys, tmp_path):
    path = write_registry(
        tmp_path / "builders.json", [("alpha", keys["alpha"]), ("beta", keys["beta"])]
    )
    return contract.load_builder_keys(path)


def firmware_lock(variant: str = "cpu") -> dict:
    """A record-ready (inputs filled, not declared) checked-firmware lock."""

    return {
        "schema": "chutes.firmware-build-lock.v1",
        "version": 1,
        "status": "not-declared",
        "recipe": "amd-sev-checked",
        "variant": variant,
        "dsc": "OvmfPkg/AmdSev/AmdSevX64.dsc",
        "edk2_dir": "/tmp/edk2-tdvf-build",
        "deviations": [{"edit": "empty-file", "path": "OvmfPkg/AmdSev/Grub/grub.efi"}],
        "patches": [{"path": "patches/amd-sev-checked/0001.patch", "sha256": "1" * 64}],
        "submodules": [[" ", "2" * 40, "BaseTools/Source/C/BrotliCompress/brotli"]],
        "container_image": "registry.example/edk2@sha256:" + "3" * 64,
        "edk2_commit": "b03a21a63e3bd001f52c527e5a57feddb53a690b",
        "source_date_epoch": 0,
        "tool_versions": {"gcc": "15.2.0"},
        "records": [],
    }


def signed_record(key: CosignKey, lock: dict, scratch: Path, **overrides) -> dict:
    record = {
        "artifact": "firmware",
        "variant": lock["variant"],
        "inputs_sha256": contract.artifact_inputs_sha256(lock),
        "output_sha256": "4" * 64,
        "builder_public_key_sha256": key.spki_sha256,
    }
    record.update(overrides)
    return dict(record, signature=key.sign_record(record, scratch))


def test_the_record_grammar_is_exact():
    lock = firmware_lock()
    unsigned = {
        "artifact": "firmware",
        "variant": "cpu",
        "inputs_sha256": contract.artifact_inputs_sha256(lock),
        "output_sha256": "4" * 64,
        "builder_public_key_sha256": "5" * 64,
    }
    assert (
        contract.validate_artifact_build_record(
            unsigned, artifact="firmware", signed=False
        )
        is unsigned
    )
    for mutation, message in (
        ({"artifact": "kernel"}, "names artifact"),
        ({"variant": "tdx"}, "variant must be one of"),
        ({"output_sha256": "not-declared"}, "lowercase SHA-256"),
        ({"inputs_sha256": "A" * 64}, "lowercase SHA-256"),
        ({"extra": 1}, "must contain exactly"),
    ):
        with pytest.raises(ValueError, match=message):
            contract.validate_artifact_build_record(
                dict(unsigned, **mutation), artifact="firmware", signed=False
            )
    # A record carried by a lock is signed; an unsigned or empty signature refuses.
    with pytest.raises(ValueError, match="must contain exactly"):
        contract.validate_artifact_build_record(unsigned, artifact="firmware")
    with pytest.raises(ValueError, match="unsigned"):
        contract.validate_artifact_build_record(
            dict(unsigned, signature=" "), artifact="firmware"
        )
    # The three kinds: firmware names its variant, a kernel its line, transcripts nothing.
    assert contract.ARTIFACT_BUILD_RECORD_KINDS == {
        "firmware": ("variant",),
        "kernel": ("line",),
        "snp-platform-tables": (),
    }
    with pytest.raises(ValueError, match="unknown build artifact"):
        contract.validate_artifact_build_record(unsigned, artifact="image")


def test_inputs_digest_ignores_only_the_declaration_fields():
    lock = firmware_lock()
    digest = contract.artifact_inputs_sha256(lock)
    declared = dict(
        lock, status="declared", expected_sha256="4" * 64, records=[{"x": 1}]
    )
    assert contract.artifact_inputs_sha256(declared) == digest
    assert digest == contract.digest(
        {
            key: value
            for key, value in lock.items()
            if key not in {"status", "expected_sha256", "records"}
        }
    )
    for key, value in (
        ("variant", "gpu"),
        ("container_image", "registry.example/edk2@sha256:" + "6" * 64),
        ("patches", []),
        ("submodules", []),
    ):
        assert contract.artifact_inputs_sha256(dict(lock, **{key: value})) != digest


def test_a_declaration_needs_two_equal_records_of_two_registered_keys(
    keys, registry, tmp_path
):
    lock = firmware_lock()
    alpha = signed_record(keys["alpha"], lock, tmp_path / "a")
    beta = signed_record(keys["beta"], lock, tmp_path / "b")
    declared = contract.declare_artifact_lock(
        lock,
        [beta, alpha],
        artifact="firmware",
        builder_keys=registry,
        subject={"variant": "cpu"},
    )
    assert declared["status"] == "declared"
    assert declared["expected_sha256"] == "4" * 64
    assert declared["records"] == sorted(
        [alpha, beta], key=lambda record: record["builder_public_key_sha256"]
    )
    # A declared lock still matches its records (the inputs digest ignores the declaration).
    assert (
        contract.verify_artifact_declaration(
            declared,
            declared["records"],
            artifact="firmware",
            builder_keys=registry,
            subject={"variant": "cpu"},
        )
        == declared["expected_sha256"]
    )
    # Without the registry the grammar, equality and distinct key digests still hold.
    assert (
        contract.verify_artifact_declaration(
            declared, declared["records"], artifact="firmware"
        )
        == "4" * 64
    )


def test_each_bad_declaration_refuses(keys, registry, tmp_path):
    lock = firmware_lock()
    alpha = signed_record(keys["alpha"], lock, tmp_path / "a")
    beta = signed_record(keys["beta"], lock, tmp_path / "b")
    gamma = signed_record(keys["gamma"], lock, tmp_path / "g")
    beta_other_output = signed_record(
        keys["beta"], lock, tmp_path / "bo", output_sha256="7" * 64
    )
    other_lock = dict(lock, edk2_commit="0" * 40)
    beta_other_lock = signed_record(keys["beta"], other_lock, tmp_path / "bl")
    gpu_lock = firmware_lock("gpu")
    beta_other_variant = dict(
        signed_record(keys["beta"], gpu_lock, tmp_path / "bv"),
    )
    tampered = dict(beta, signature=alpha["signature"])
    cases = (
        ([alpha], "exactly two build records"),
        ([alpha, alpha], "one builder key"),
        ([alpha, gamma], "outside the builder registry"),
        ([alpha, beta_other_output], "it is not reproduced"),
        ([alpha, beta_other_lock], "differ"),
        ([alpha, beta_other_variant], "differ"),
        ([alpha, tampered], "does not verify under its registry key"),
    )
    for records, message in cases:
        with pytest.raises(ValueError, match=message):
            contract.declare_artifact_lock(
                lock,
                records,
                artifact="firmware",
                builder_keys=registry,
                subject={"variant": "cpu"},
            )
    # Two equal records over another lock, or naming another variant, refuse as well.
    alpha_other = signed_record(keys["alpha"], other_lock, tmp_path / "ao")
    with pytest.raises(ValueError, match="made over another lock"):
        contract.verify_artifact_declaration(
            lock, [alpha_other, beta_other_lock], artifact="firmware"
        )
    alpha_gpu = signed_record(keys["alpha"], gpu_lock, tmp_path / "ag")
    with pytest.raises(ValueError, match="another variant|made over another lock"):
        contract.verify_artifact_declaration(
            gpu_lock,
            [alpha_gpu, beta_other_variant],
            artifact="firmware",
            subject={"variant": "cpu"},
        )
    # Declaring needs the registry and an undeclared lock.
    with pytest.raises(ValueError, match="needs the builder registry"):
        contract.declare_artifact_lock(
            lock, [alpha, beta], artifact="firmware", builder_keys=None
        )
    declared = contract.declare_artifact_lock(
        lock, [alpha, beta], artifact="firmware", builder_keys=registry
    )
    with pytest.raises(ValueError, match="already declared"):
        contract.declare_artifact_lock(
            declared, [alpha, beta], artifact="firmware", builder_keys=registry
        )


def test_sign_artifact_record_names_and_verifies_the_builder_key(keys, tmp_path):
    lock = firmware_lock()
    signed = contract.sign_artifact_record(
        {
            "artifact": "firmware",
            "variant": "cpu",
            "inputs_sha256": contract.artifact_inputs_sha256(lock),
            "output_sha256": "4" * 64,
        },
        signing_key=keys["alpha"].private,
        builder_public_key=keys["alpha"].public,
    )
    assert signed["builder_public_key_sha256"] == keys["alpha"].spki_sha256
    contract.verify_record_signature(
        contract.unsigned_artifact_record(signed),
        signed["signature"],
        keys["alpha"].pem,
    )
    # A signing key that does not sign for the named public key refuses.
    with pytest.raises(ValueError, match="does not sign for --builder-public-key"):
        contract.sign_artifact_record(
            {
                "artifact": "firmware",
                "variant": "cpu",
                "inputs_sha256": "1" * 64,
                "output_sha256": "4" * 64,
            },
            signing_key=keys["beta"].private,
            builder_public_key=keys["alpha"].public,
        )


def test_the_registry_is_a_run_time_input(tmp_path, monkeypatch):
    monkeypatch.delenv(contract.BUILDER_KEYS_ENV, raising=False)
    assert contract.builder_keys_path(None) is None
    explicit = tmp_path / "explicit.json"
    assert contract.builder_keys_path(explicit) == explicit
    monkeypatch.setenv(contract.BUILDER_KEYS_ENV, str(tmp_path / "env.json"))
    assert contract.builder_keys_path(None) == tmp_path / "env.json"
    assert contract.builder_keys_path(explicit) == explicit
    # No registry is committed in the tree.
    root = Path(__file__).resolve().parents[2]
    for path in (root / "firmware", root / "guest-tools"):
        assert not [
            item
            for item in path.rglob("*.json")
            if "release-builder-keys" in item.read_text(errors="replace")
            and '"builders"' in item.read_text(errors="replace")
        ]


# --- The SEV-SNP platform-table transcripts ---------------------------------------


def _platform_tables_driver():
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "build_records_snp_platform_tables",
        root / "guest-tools/scripts/snp-platform-tables.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def platform_tables_body(*, gpu: bool = False) -> dict:
    """A record-ready (predicted, not declared) platform-table document body."""

    body = {
        "schema": "chutes.snp-platform-tables.v1",
        "version": 1,
        "status": "not-declared",
        "firmware": {"cpu": "1" * 64, "gpu": "2" * 64},
        "qemu": {
            "package_version": "1:10.2.1+ds-1ubuntu3.2",
            "binary_sha256": "3" * 64,
        },
        "contract_sha256": "4" * 64,
        "roles": {
            "chute": {"transcripts": [{"id": "1vcpu-8g", "sha384": "5" * 96}]},
            "storage": {"transcripts": [{"id": "1vcpu-8g", "sha384": "6" * 96}]},
        },
        "records": [],
    }
    if gpu:
        body["gpu"] = {"document_sha256": "7" * 64, "shapes": [], "token": "x"}
    return body


DUMP_IMAGE = "registry.example/qemu-acpi-dump-snp@sha256:" + "8" * 64


def test_the_platform_tables_inputs_cover_every_prediction_input():
    driver = _platform_tables_driver()
    body = platform_tables_body()
    inputs = driver.inputs_document(body, dump_image=DUMP_IMAGE)
    assert inputs == {
        "schema": "chutes.snp-platform-tables-inputs.v1",
        "contract_sha256": "4" * 64,
        "firmware": {"cpu": "1" * 64, "gpu": "2" * 64},
        "qemu": {
            "package_version": "1:10.2.1+ds-1ubuntu3.2",
            "binary_sha256": "3" * 64,
        },
        "dump_image": DUMP_IMAGE,
    }
    record = driver.unsigned_record(body, dump_image=DUMP_IMAGE)
    assert record == {
        "artifact": "snp-platform-tables",
        "inputs_sha256": contract.artifact_inputs_sha256(inputs),
        "output_sha256": contract.digest(
            {k: v for k, v in body.items() if k not in {"status", "records"}}
        ),
    }
    contract.validate_artifact_build_record(
        dict(record, builder_public_key_sha256="9" * 64),
        artifact="snp-platform-tables",
        signed=False,
    )
    # Each input moves the inputs digest; the declaration fields move nothing.
    for change in (
        lambda d: d.update(contract_sha256="0" * 64),
        lambda d: d["firmware"].update(cpu="0" * 64),
        lambda d: d["firmware"].update(gpu="0" * 64),
        lambda d: d["qemu"].update(package_version="1:10.2.1+ds-1ubuntu4"),
        lambda d: d["qemu"].update(binary_sha256="0" * 64),
    ):
        moved = platform_tables_body()
        change(moved)
        assert (
            driver.unsigned_record(moved, dump_image=DUMP_IMAGE)["inputs_sha256"]
            != record["inputs_sha256"]
        )
    other_image = DUMP_IMAGE.replace("8" * 64, "0" * 64)
    assert (
        driver.unsigned_record(body, dump_image=other_image)["inputs_sha256"]
        != record["inputs_sha256"]
    )
    declared = dict(body, status="declared", records=[{"x": 1}])
    assert driver.unsigned_record(declared, dump_image=DUMP_IMAGE) == record
    # With a gpu section the SEV-SNP GPU document's digest is an input too.
    with_gpu = platform_tables_body(gpu=True)
    assert driver.inputs_document(with_gpu, dump_image=DUMP_IMAGE)[
        "gpu_document_sha256"
    ] == ("7" * 64)
    other_document = platform_tables_body(gpu=True)
    other_document["gpu"]["document_sha256"] = "0" * 64
    assert (
        driver.unsigned_record(with_gpu, dump_image=DUMP_IMAGE)["inputs_sha256"]
        != driver.unsigned_record(other_document, dump_image=DUMP_IMAGE)[
            "inputs_sha256"
        ]
    )
    # A platform-table record names no variant and no line.
    for extra in ({"variant": "cpu"}, {"line": "7.0.0-30"}):
        with pytest.raises(ValueError, match="must contain exactly"):
            contract.validate_artifact_build_record(
                dict(record, builder_public_key_sha256="9" * 64, **extra),
                artifact="snp-platform-tables",
                signed=False,
            )


def test_platform_tables_follow_the_one_declaration_rule(keys, registry, tmp_path):
    driver = _platform_tables_driver()
    body = platform_tables_body()
    inputs = driver.inputs_document(body, dump_image=DUMP_IMAGE)

    def signed(key, scratch, **overrides):
        record = dict(
            driver.unsigned_record(body, dump_image=DUMP_IMAGE),
            builder_public_key_sha256=key.spki_sha256,
        )
        record.update(overrides)
        return dict(record, signature=key.sign_record(record, scratch))

    alpha, beta = signed(keys["alpha"], tmp_path / "a"), signed(
        keys["beta"], tmp_path / "b"
    )
    assert contract.verify_artifact_declaration(
        inputs, [alpha, beta], artifact="snp-platform-tables", builder_keys=registry
    ) == driver.body_sha256(body)
    declared = driver.declare(
        body, [beta, alpha], builder_keys=registry, dump_image=DUMP_IMAGE
    )
    assert declared["status"] == "declared"
    assert [r["builder_public_key_sha256"] for r in declared["records"]] == sorted(
        [keys["alpha"].spki_sha256, keys["beta"].spki_sha256]
    )
    gamma = signed(keys["gamma"], tmp_path / "g")
    beta_other_output = signed(keys["beta"], tmp_path / "bo", output_sha256="0" * 64)
    for pair, message in (
        ([alpha], "exactly two build records"),
        ([alpha, alpha], "one builder key"),
        ([alpha, gamma], "outside the builder registry"),
        ([alpha, beta_other_output], "it is not reproduced"),
        ([alpha, dict(beta, signature=alpha["signature"])], "does not verify"),
    ):
        with pytest.raises(ValueError, match=message):
            driver.declare(body, pair, builder_keys=registry, dump_image=DUMP_IMAGE)
    # Two equal records whose output is not this body's refuse at the body check.
    alpha_other = signed(keys["alpha"], tmp_path / "ao", output_sha256="0" * 64)
    with pytest.raises(ValueError, match="another body"):
        driver.declare(
            body,
            [alpha_other, beta_other_output],
            builder_keys=registry,
            dump_image=DUMP_IMAGE,
        )


# --- The guest-kernel lines --------------------------------------------------------

KERNEL_LOCKS = {
    "7.0.0-30-generic": "kernel-7.0.0-30.30.json",
    "7.0.0-28-generic": "kernel-hwe-7.0.0-28.28.json",
}


def kernel_lock(line: str = "7.0.0-30-generic") -> dict:
    """The committed guest-kernel lock of ``line`` with synthetic build-step values (record-ready:
    the committed declaration, its digest and records, set aside).
    """

    import json

    root = Path(__file__).resolve().parents[2]
    lock = json.loads(
        (root / "guest-tools/build-inputs" / KERNEL_LOCKS[line]).read_bytes()
    )
    lock.pop("expected_sha256", None)
    lock.update(
        status="not-declared",
        records=[],
        config_sha256="1" * 64,
        signing_cert_sha256="2" * 64,
        patches=[{"path": "patches/x/0001.patch", "sha256": "3" * 64}],
        container_image="registry.example/kernel@sha256:" + "4" * 64,
        tool_versions={"gcc": {"driver": "x86_64-linux-gnu-gcc"}},
    )
    return lock


def test_kernel_lines_follow_the_one_declaration_rule(keys, registry, tmp_path):
    lock = kernel_lock()

    def signed(key, scratch, lock=lock, **overrides):
        record = {
            "artifact": "kernel",
            "line": lock["line"],
            "inputs_sha256": contract.artifact_inputs_sha256(lock),
            "output_sha256": "5" * 64,
            "builder_public_key_sha256": key.spki_sha256,
        }
        record.update(overrides)
        return dict(record, signature=key.sign_record(record, scratch))

    alpha, beta = signed(keys["alpha"], tmp_path / "a"), signed(
        keys["beta"], tmp_path / "b"
    )
    declared = contract.declare_artifact_lock(
        lock,
        [beta, alpha],
        artifact="kernel",
        builder_keys=registry,
        subject={"line": "7.0.0-30-generic"},
    )
    assert (declared["status"], declared["expected_sha256"]) == ("declared", "5" * 64)
    # A declared lock still matches its records; declaring moves no inputs digest (the
    # build-input locks carry exactly this digest).
    assert contract.artifact_inputs_sha256(declared) == contract.artifact_inputs_sha256(
        lock
    )
    # A record names its line: the other line's record, or one over the other line's lock,
    # never declares this lock.
    hwe = kernel_lock("7.0.0-28-generic")
    beta_hwe = signed(keys["beta"], tmp_path / "bh", lock=hwe)
    with pytest.raises(ValueError, match="differ"):
        contract.declare_artifact_lock(
            lock,
            [alpha, beta_hwe],
            artifact="kernel",
            builder_keys=registry,
            subject={"line": "7.0.0-30-generic"},
        )
    alpha_hwe = signed(keys["alpha"], tmp_path / "ah", lock=hwe)
    with pytest.raises(ValueError, match="made over another lock"):
        contract.verify_artifact_declaration(
            lock, [alpha_hwe, beta_hwe], artifact="kernel"
        )
    with pytest.raises(ValueError, match="another line"):
        contract.verify_artifact_declaration(
            hwe,
            [alpha_hwe, beta_hwe],
            artifact="kernel",
            subject={"line": "7.0.0-30-generic"},
        )
    gamma = signed(keys["gamma"], tmp_path / "g")
    for pair, message in (
        ([alpha], "exactly two build records"),
        ([alpha, alpha], "one builder key"),
        ([alpha, gamma], "outside the builder registry"),
        (
            [alpha, signed(keys["beta"], tmp_path / "bo", output_sha256="6" * 64)],
            "it is not reproduced",
        ),
        ([alpha, dict(beta, signature=alpha["signature"])], "does not verify"),
    ):
        with pytest.raises(ValueError, match=message):
            contract.declare_artifact_lock(
                lock,
                pair,
                artifact="kernel",
                builder_keys=registry,
                subject={"line": "7.0.0-30-generic"},
            )
    # A kernel record names a line; an empty one refuses.
    with pytest.raises(ValueError, match="must name its kernel line"):
        contract.validate_artifact_build_record(
            dict(alpha, line=" "), artifact="kernel"
        )
