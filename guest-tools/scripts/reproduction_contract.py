"""Build locks and build records: canonical JSON, checked fail-closed by the offline build tools.

It defines the build locks and records of the firmware variants and guest-kernel lines, and the
build record of a whole Chutes guest image (disk image, kernel, initrd, command line and predicted
measurements).

A builder key names who signed a record, not that the builders are independent of each other. A
match shows that two builds of the same inputs gave the same bytes. It does not show that the
output works on hardware, or that the distribution tools themselves (QEMU, compilers) reproduce.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

REQUIRED_ARTIFACTS = frozenset(
    {
        "qcow2",
        "kernel",
        "initrd",
        "cmdline",
        "rootfs_manifest",
        "verity_roothash",
        "provenance",
        "predicted_measurements",
    }
)
SOURCE_KEYS = {
    "repository",
    "commit",
    "source_manifest_sha256",
    "generated_allowlist_sha256",
    "launch_public_key_id",
    "launch_key_epoch",
}
INPUT_KEYS = {"lock_sha256", "apt_snapshot", "base_image_sha256", "toolchain"}
# Every class names qemu, its firmware and the root reconstructor; the measurement tool is the
# class's own (bare-metal TDX: tdx-measure, bare-metal SEV-SNP: sev-snp-measure, GCP: none).
COMMON_TOOL_KEYS = frozenset({"qemu", "firmware", "rootfs_reconstructor_version"})
CLASS_MEASURE_TOOL_KEYS = {
    ("tdx", "bare-metal"): frozenset(
        {"tdx_measure_image_digest", "tdx_measure_commit"}
    ),
    ("sev-snp", "bare-metal"): frozenset({"sev_snp_measure"}),
    ("tdx", "gcp"): frozenset(),
    ("sev-snp", "gcp"): frozenset(),
}
# Each toolchain field (its path) and the kind of value it holds.
TOOLCHAIN_FIELD_KINDS = {
    ("qemu", "package"): "package",
    ("qemu", "package_version"): "package_version",
    ("qemu", "binary_sha256"): "digest",
    ("qemu", "deb_sha256"): "digest",
    ("qemu", "reproduced"): "unreproduced",
    ("firmware", "filename"): "filename",
    ("firmware", "sha256"): "digest",
    ("firmware", "edk2_tag"): "edk2_tag",
    ("firmware", "edk2_commit"): "commit",
    ("firmware", "reproduced"): "unreproduced",
    ("rootfs_reconstructor_version",): "reconstructor_version",
    ("tdx_measure_image_digest",): "digest",
    ("tdx_measure_commit",): "commit",
    ("sev_snp_measure", "version"): "tool_version",
    ("sev_snp_measure", "wheel_sha256"): "digest",
}
_COMMON_FIELDS = frozenset(
    path
    for path in TOOLCHAIN_FIELD_KINDS
    if path[0] in COMMON_TOOL_KEYS and path[-1] not in {"edk2_tag", "edk2_commit"}
)
_EDK2_FIELDS = frozenset({("firmware", "edk2_tag"), ("firmware", "edk2_commit")})
CLASS_TOOLCHAIN_FIELDS = {
    build_class: _COMMON_FIELDS
    | (_EDK2_FIELDS if build_class[1] == "bare-metal" else frozenset())
    | frozenset(path for path in TOOLCHAIN_FIELD_KINDS if path[0] in tools)
    for build_class, tools in CLASS_MEASURE_TOOL_KEYS.items()
}
# The one accepted non-identity: a bare-metal TDX record may name the TDVF's edk2 commit as
# not-declared, for a TDVF whose firmware-input record names no commit. Exactly that value, only
# in that field, only for that class.
TOOLCHAIN_FIELD_EXCEPTIONS = {
    ("tdx", "bare-metal"): {("firmware", "edk2_commit"): frozenset({"not-declared"})},
}
# Placeholder words, compared case-insensitively after strip, with runs of whitespace and
# underscores read as "-" ("Not Applicable", "not_declared").
TOOLCHAIN_PLACEHOLDERS = frozenset(
    {
        "",
        "-",
        "--",
        "?",
        "0",
        "n/a",
        "n.a.",
        "na",
        "nil",
        "none",
        "null",
        "unknown",
        "unset",
        "undefined",
        "missing",
        "placeholder",
        "tbd",
        "todo",
        "fixme",
        "xxx",
        "not-applicable",
        "not-available",
        "not-declared",
        "not-set",
    }
)
# Digests and commits of nothing: all zeros, and the SHA-256 / SHA-1 of empty input.
NULL_DIGESTS = frozenset({"0" * 64, hashlib.sha256(b"").hexdigest()})
NULL_COMMITS = frozenset({"0" * 40, hashlib.sha1(b"").hexdigest()})  # nosec B324
TOOLCHAIN_VALUE_PATTERNS = {
    # a Debian package name and version
    "package": re.compile(r"[a-z0-9][a-z0-9.+-]+"),
    "package_version": re.compile(r"(?:[0-9]+:)?[0-9][A-Za-z0-9.+~-]*"),
    # a file name, or an absolute path of plain segments (no "." or ".." segment)
    "filename": re.compile(
        r"/?(?:[A-Za-z0-9][A-Za-z0-9._+-]*/)*[A-Za-z0-9][A-Za-z0-9._+-]*"
    ),
    # an upstream edk2 stable tag
    "edk2_tag": re.compile(r"edk2-stable[0-9]{6}"),
    # a 40-hex Git commit ID
    "commit": re.compile(r"[0-9a-f]{40}"),
    # a PEP 440 release (sev-snp-measure)
    "tool_version": re.compile(
        r"[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc|\.post|\.dev)[0-9]+)*"
    ),
    # the root reconstructor's version, or the source commit that carries it
    "reconstructor_version": re.compile(r"[0-9]+(?:\.[0-9]+)*|[0-9a-f]{40}"),
}
HEX = re.compile(r"[0-9a-f]{64}\Z")
GIT_OBJECT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# GPU: the build-cache binding preimage installed in the measured root; CPU: derived from the
# provenance's build identity. A development build is re-derived from the binding.
GPU_BINDING_SCHEMA = "chutes.gpu-build-cache-binding"
GPU_BINDING_REQUIRED_KEYS = frozenset(
    {"schema", "version", "source_manifest_sha256", "build_inputs_sha256"}
)
GPU_BINDING_OPTIONAL_KEYS = frozenset({"extra_vars_sha256", "owner_application"})
# Each builder signs its record with its own key (``builder_public_key_sha256``: sha256 of the P-256
# SPKI DER); a verifier requires two distinct registry keys, neither the comparison key.
BUILDER_KEYS_SCHEMA = "chutes.release-builder-keys.v1"
BUILDER_REGISTRY_SIZE = (2, 16)
# The DER prefix of a P-256 SubjectPublicKeyInfo (id-ecPublicKey, prime256v1, BIT STRING 66).
P256_SPKI_PREFIX = bytes.fromhex("3059301306072a8648ce3d020106082a8648ce3d030107034200")
CPU_BINDING_SCHEMA = "chutes.cpu-build-binding"
CPU_BINDING_KEYS = frozenset(
    {
        "schema",
        "version",
        "build_inputs_sha256",
        "trust_anchors_sha256",
        "debug_build",
        "dev_identity",
    }
)


def canonical_bytes(value: dict) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("ascii")
        + b"\n"
    )


def sha256_file(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular non-symlink input: {path}")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value: dict) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_document(path: Path) -> dict:
    sha256_file(path)
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or canonical_bytes(value) != raw:
        raise ValueError("evidence must be canonical ASCII JSON plus newline")
    return value


def _keys(value: object, expected: set, label: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} must contain exactly {sorted(expected)}")
    return value


def _sha(value: object, label: str) -> None:
    if not isinstance(value, str) or HEX.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _pem_spki_der(pem: bytes | str, label: str) -> bytes:
    text = pem.decode("ascii") if isinstance(pem, bytes) else pem
    lines = [line.strip() for line in text.strip().splitlines()]
    if (
        len(lines) < 3
        or lines[0] != "-----BEGIN PUBLIC KEY-----"
        or lines[-1] != "-----END PUBLIC KEY-----"
    ):
        raise ValueError(f"{label} must be one PEM public key")
    try:
        return base64.b64decode("".join(lines[1:-1]), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"{label} is not base64 PEM") from exc


def public_key_spki_sha256(pem: bytes | str, label: str = "public key") -> str:
    """sha256 of a PEM public key's SubjectPublicKeyInfo DER (any key type)."""

    return hashlib.sha256(_pem_spki_der(pem, label)).hexdigest()


def p256_spki_sha256(pem: bytes | str, label: str = "builder public key") -> str:
    """sha256 of a P-256 public key's SubjectPublicKeyInfo DER; any other key is refused."""

    der = _pem_spki_der(pem, label)
    if len(der) != 91 or not der.startswith(P256_SPKI_PREFIX) or der[26] != 0x04:
        raise ValueError(f"{label} must be an uncompressed P-256 public key")
    return hashlib.sha256(der).hexdigest()


def load_builder_keys(path: Path) -> dict[str, dict]:
    """The builder-key registry (``chutes.release-builder-keys.v1``), keyed by SPKI digest."""

    document = load_document(path)
    _keys(document, {"schema", "version", "builders"}, "builder registry")
    if (
        document["schema"] != BUILDER_KEYS_SCHEMA
        or type(document["version"]) is not int
        or document["version"] != 1
    ):
        raise ValueError(f"builder registry is not {BUILDER_KEYS_SCHEMA}")
    builders = document["builders"]
    low, high = BUILDER_REGISTRY_SIZE
    if not isinstance(builders, list) or not low <= len(builders) <= high:
        raise ValueError(f"builder registry must list {low}..{high} builders")
    registry: dict[str, dict] = {}
    identities = set()
    for entry in builders:
        _keys(entry, {"builder_id", "public_key_pem"}, "builder registry entry")
        builder_id = entry["builder_id"]
        if (
            not isinstance(builder_id, str)
            or not builder_id.strip()
            or len(builder_id) > 256
            or builder_id in identities
        ):
            raise ValueError("builder registry ids must be unique non-empty strings")
        if not isinstance(entry["public_key_pem"], str):
            raise ValueError("builder registry keys must be PEM strings")
        key = p256_spki_sha256(entry["public_key_pem"], f"builder {builder_id} key")
        if key in registry:
            raise ValueError("builder registry keys must be distinct")
        identities.add(builder_id)
        registry[key] = dict(entry)
    return registry


def verify_record_signature(record: dict, signature: str, public_key_pem: str) -> None:
    """cosign verify-blob of a builder's signature over its canonical record bytes."""

    if not isinstance(signature, str) or not signature.strip():
        raise ValueError(f"builder {record.get('builder_id')!r} record is unsigned")
    with tempfile.TemporaryDirectory(prefix="chutes-builder-record-") as scratch:
        payload = Path(scratch) / "record.json"
        signature_path = Path(scratch) / "record.sig"
        key = Path(scratch) / "builder.pub"
        payload.write_bytes(canonical_bytes(record))
        signature_path.write_text(signature.strip() + "\n", encoding="ascii")
        key.write_text(public_key_pem, encoding="ascii")
        try:
            verify_signature(payload, signature_path, key)
        except subprocess.CalledProcessError as exc:
            raise ValueError(
                f"builder {record.get('builder_id')!r} record signature does not verify "
                "under its registry key"
            ) from exc


def verify_builder_signatures(
    pairs: list[tuple[dict, str]],
    *,
    builder_keys: dict[str, dict],
    comparison_public_key: Path | None,
) -> None:
    """Each record verifies under the registry key it names, whose id is the record's; two
    distinct keys; never the key that verifies the comparison."""

    comparison = (
        public_key_spki_sha256(comparison_public_key.read_bytes(), "comparison key")
        if comparison_public_key is not None
        else None
    )
    keys = set()
    for record, signature in pairs:
        named = record.get("builder_public_key_sha256")
        entry = builder_keys.get(named)
        if entry is None:
            raise ValueError(
                f"builder {record.get('builder_id')!r} record names a key outside the "
                "builder registry"
            )
        if entry["builder_id"] != record.get("builder_id"):
            raise ValueError(
                "the registry builder_id of the record's key differs from the record's"
            )
        if named == comparison:
            raise ValueError("the comparison (provenance) key is never a builder key")
        verify_record_signature(record, signature, entry["public_key_pem"])
        keys.add(named)
    if len(keys) != 2:
        raise ValueError("a reproduction requires two distinct registry builder keys")


def binding_dev_overlays_applied(binding: object) -> bool:
    """Validate a build binding of either schema; return whether it marks a development build."""

    if not isinstance(binding, dict) or not binding:
        raise ValueError("build binding is required")
    schema = binding.get("schema")
    if schema not in {GPU_BINDING_SCHEMA, CPU_BINDING_SCHEMA}:
        raise ValueError(f"unknown build binding schema: {schema!r}")
    if type(binding.get("version")) is not int or binding["version"] != 1:
        raise ValueError(f"unsupported {schema} version")
    if schema == CPU_BINDING_SCHEMA:
        _keys(binding, set(CPU_BINDING_KEYS), "CPU build binding")
        for key in ("build_inputs_sha256", "trust_anchors_sha256"):
            _sha(binding[key], f"binding.{key}")
        if not all(
            isinstance(binding[key], bool) for key in ("debug_build", "dev_identity")
        ):
            raise ValueError("CPU build binding posture flags must be booleans")
        return binding["debug_build"] or binding["dev_identity"]
    keys = set(binding)
    if (
        not GPU_BINDING_REQUIRED_KEYS <= keys
        or keys - GPU_BINDING_REQUIRED_KEYS - GPU_BINDING_OPTIONAL_KEYS
    ):
        raise ValueError("GPU build binding has missing or unknown fields")
    for key in ("source_manifest_sha256", "build_inputs_sha256"):
        _sha(binding[key], f"binding.{key}")
    if "extra_vars_sha256" in binding:
        overlays = binding["extra_vars_sha256"]
        if not isinstance(overlays, list) or not overlays:
            raise ValueError("binding.extra_vars_sha256 must list the overlay digests")
        for value in overlays:
            _sha(value, "binding.extra_vars_sha256")
    if "owner_application" in binding:
        owner = _keys(
            binding["owner_application"], {"sha256", "entrypoint"}, "owner_application"
        )
        _sha(owner["sha256"], "owner_application.sha256")
    return bool(binding.get("extra_vars_sha256"))


def is_placeholder(value: str) -> bool:
    """A placeholder word (``TOOLCHAIN_PLACEHOLDERS``), whatever its case and spacing."""

    return re.sub(r"[\s_]+", "-", value.strip().lower()) in TOOLCHAIN_PLACEHOLDERS


def _toolchain_fields(toolchain: dict) -> dict:
    fields = {}
    for key, value in toolchain.items():
        if isinstance(value, dict):
            fields.update({(key, field): item for field, item in value.items()})
        else:
            fields[(key,)] = value
    return fields


def _toolchain_value(kind: str, value: object, label: str) -> None:
    if kind == "unreproduced":
        # Two equal guest builds do not show that the toolchain binaries themselves reproduce.
        if value is not False:
            raise ValueError(
                "toolchain reproduction needs separate qualification evidence"
            )
        return
    if kind == "digest":
        _sha(value, label)
        if value in NULL_DIGESTS:
            raise ValueError(f"{label} is the digest of nothing, not of the tool")
        return
    if not isinstance(value, str) or is_placeholder(value):
        raise ValueError(f"{label} must name the tool the build ran, not a placeholder")
    if TOOLCHAIN_VALUE_PATTERNS[kind].fullmatch(value) is None:
        raise ValueError(f"{label} is not a {kind.replace('_', ' ')}: {value!r}")
    if value in NULL_COMMITS:
        raise ValueError(f"{label} is the commit ID of nothing")


def validate_toolchain(toolchain: object) -> dict:
    """The exact toolchain of one build class (``CLASS_TOOLCHAIN_FIELDS``): every field of its
    kind's shape (``TOOLCHAIN_VALUE_PATTERNS``; digests lowercase SHA-256), no placeholder
    word, no digest or commit of nothing, and only the class's pinned exception."""

    fields = _toolchain_fields(toolchain) if isinstance(toolchain, dict) else {}
    classes = [
        build_class
        for build_class, expected in CLASS_TOOLCHAIN_FIELDS.items()
        if set(fields) == expected
    ]
    if not classes:
        raise ValueError(
            "toolchain must name exactly its class's measurement tool and fields: qemu, "
            "firmware (with edk2_tag and edk2_commit on bare metal), "
            "rootfs_reconstructor_version, and tdx_measure_image_digest and "
            "tdx_measure_commit (bare-metal TDX), sev_snp_measure (bare-metal SEV-SNP) "
            "or no measurement tool (GCP)"
        )
    for path, value in sorted(fields.items()):
        if isinstance(value, str) and any(
            value in TOOLCHAIN_FIELD_EXCEPTIONS.get(build_class, {}).get(path, ())
            for build_class in classes
        ):
            continue
        _toolchain_value(
            TOOLCHAIN_FIELD_KINDS[path], value, "toolchain." + ".".join(path)
        )
    return toolchain


def require_class_toolchain(toolchain: dict, provenance: dict) -> None:
    """The record names exactly the measurement tool of the class its provenance names."""

    tee_type, provider = provenance.get("tee_type"), provenance.get("provider")
    expected = CLASS_MEASURE_TOOL_KEYS.get((tee_type, provider))
    if expected is None:
        raise ValueError(
            f"the provenance names no build class with a toolchain rule: tee_type "
            f"{tee_type!r}, provider {provider!r}"
        )
    named = set(toolchain) - COMMON_TOOL_KEYS
    if (
        named != expected
        or set(_toolchain_fields(toolchain))
        != CLASS_TOOLCHAIN_FIELDS[(tee_type, provider)]
    ):
        raise ValueError(
            f"the {provider} {tee_type} class's build record names the measurement tool "
            f"fields {sorted(expected)}, not {sorted(named)}"
        )


def validate_build_record(record: dict) -> dict:
    _keys(
        record,
        {
            "schema",
            "version",
            "builder_id",
            "environment_digest",
            "built_at",
            "source",
            "build_inputs",
            "binding",
            "artifacts",
            "dev_overlays_applied",
            "builder_public_key_sha256",
        },
        "build record",
    )
    if (
        record["schema"] != "chutes.build-record.v1"
        or type(record["version"]) is not int
        or record["version"] != 1
    ):
        raise ValueError("unsupported build record")
    for name in ("builder_id", "built_at"):
        if not isinstance(record[name], str) or not record[name].strip():
            raise ValueError(f"missing {name}")
    _sha(record["environment_digest"], "environment_digest")
    _sha(record["builder_public_key_sha256"], "builder_public_key_sha256")
    source = _keys(record["source"], SOURCE_KEYS, "source")
    for key in ("source_manifest_sha256", "generated_allowlist_sha256"):
        _sha(source[key], key)
    if GIT_OBJECT_ID.fullmatch(str(source["commit"])) is None:
        raise ValueError("source commit must be an exact Git object ID")
    if (
        not source["repository"]
        or not source["launch_public_key_id"]
        or type(source["launch_key_epoch"]) is not int
        or source["launch_key_epoch"] < 1
    ):
        raise ValueError("source repository and launch signer identity are required")
    inputs = _keys(record["build_inputs"], INPUT_KEYS, "build_inputs")
    for key in ("lock_sha256", "base_image_sha256"):
        _sha(inputs[key], key)
    if not isinstance(inputs["apt_snapshot"], str) or not inputs["apt_snapshot"]:
        raise ValueError("apt snapshot must be explicit")
    validate_toolchain(inputs["toolchain"])
    development = binding_dev_overlays_applied(record["binding"])
    if type(record["dev_overlays_applied"]) is not bool:
        raise ValueError("dev_overlays_applied must be boolean")
    if record["dev_overlays_applied"] != development:
        raise ValueError("development posture does not match build binding")
    artifacts = record["artifacts"]
    if not isinstance(artifacts, dict) or not REQUIRED_ARTIFACTS.issubset(artifacts):
        raise ValueError("build record is missing required artifact coverage")
    for name, value in artifacts.items():
        _sha(value, f"artifacts.{name}")
    return record


# Locked build outputs (firmware variants, guest-kernel lines, SEV-SNP platform-table transcripts).
# ``inputs_sha256`` excludes ``status``, ``expected_sha256`` and ``records``, so declaring a lock does
# not change it; a lock is declared only from two equal records signed by two distinct registry keys.
ARTIFACT_BUILD_RECORD_KINDS = {
    "firmware": ("variant",),
    "kernel": ("line",),
    "snp-platform-tables": (),
}
ARTIFACT_RECORD_BASE_KEYS = frozenset(
    {"artifact", "inputs_sha256", "output_sha256", "builder_public_key_sha256"}
)
ARTIFACT_LOCK_UNSIGNED_KEYS = frozenset({"status", "expected_sha256", "records"})
FIRMWARE_VARIANTS = ("cpu", "gpu")
BUILDER_KEYS_ENV = "CHUTES_RELEASE_BUILDER_KEYS"


def artifact_inputs_sha256(lock: dict) -> str:
    """The canonical digest of a build lock without its declaration fields."""

    if not isinstance(lock, dict):
        raise ValueError("a build lock must be an object")
    return digest(
        {
            key: value
            for key, value in lock.items()
            if key not in ARTIFACT_LOCK_UNSIGNED_KEYS
        }
    )


def validate_artifact_build_record(
    record: object, *, artifact: str, signed: bool = True
) -> dict:
    """The exact grammar of one artifact build record (``signature`` present when ``signed``)."""

    if artifact not in ARTIFACT_BUILD_RECORD_KINDS:
        raise ValueError(f"unknown build artifact {artifact!r}")
    expected = set(ARTIFACT_RECORD_BASE_KEYS) | set(
        ARTIFACT_BUILD_RECORD_KINDS[artifact]
    )
    if signed:
        expected.add("signature")
    _keys(record, expected, f"{artifact} build record")
    if record["artifact"] != artifact:
        raise ValueError(f"build record names artifact {record['artifact']!r}")
    for key in ("inputs_sha256", "output_sha256", "builder_public_key_sha256"):
        _sha(record[key], f"{artifact} build record {key}")
    if artifact == "firmware" and record["variant"] not in FIRMWARE_VARIANTS:
        raise ValueError(
            f"firmware build record variant must be one of {FIRMWARE_VARIANTS}"
        )
    if artifact == "kernel" and (
        not isinstance(record["line"], str) or not record["line"].strip()
    ):
        raise ValueError("kernel build record must name its kernel line")
    if signed and (
        not isinstance(record["signature"], str) or not record["signature"].strip()
    ):
        raise ValueError(f"{artifact} build record is unsigned")
    return record


def unsigned_artifact_record(record: dict) -> dict:
    """The record bytes a builder signs: everything but ``signature``."""

    return {key: value for key, value in record.items() if key != "signature"}


def sign_artifact_record(
    record: dict, *, signing_key: Path, builder_public_key: Path
) -> dict:
    """Name the builder's key, sign the canonical record bytes with its own cosign key and
    verify the signature under the named public key before returning the signed record.
    """

    unsigned = dict(record)
    sha256_file(builder_public_key)
    unsigned["builder_public_key_sha256"] = p256_spki_sha256(
        builder_public_key.read_text(encoding="ascii"), "--builder-public-key"
    )
    validate_artifact_build_record(
        unsigned, artifact=unsigned.get("artifact"), signed=False
    )
    sha256_file(signing_key)
    with tempfile.TemporaryDirectory(prefix="chutes-artifact-record-") as scratch:
        payload = Path(scratch) / "record.json"
        signature = Path(scratch) / "record.sig"
        payload.write_bytes(canonical_bytes(unsigned))
        subprocess.run(  # nosec B603 B607 - fixed argv
            [
                "cosign",
                "sign-blob",
                "--yes",
                "--tlog-upload=false",
                "--key",
                str(signing_key),
                "--output-signature",
                str(signature),
                str(payload),
            ],
            check=True,
            capture_output=True,
        )
        try:
            verify_signature(payload, signature, builder_public_key)
        except subprocess.CalledProcessError as exc:
            raise ValueError(
                "--signing-key does not sign for --builder-public-key"
            ) from exc
        signed = dict(unsigned, signature=signature.read_text(encoding="ascii").strip())
    return validate_artifact_build_record(
        signed, artifact=signed["artifact"], signed=True
    )


def builder_keys_path(path: Path | None) -> Path | None:
    """``--builder-keys`` or, when absent, ``CHUTES_RELEASE_BUILDER_KEYS``."""

    if path is not None:
        return path
    configured = os.environ.get(BUILDER_KEYS_ENV, "").strip()
    return Path(configured) if configured else None


def verify_artifact_declaration(
    lock: dict,
    records: object,
    *,
    artifact: str,
    builder_keys: dict[str, dict] | None = None,
    subject: dict | None = None,
) -> str:
    """Two equal signed records of two distinct builder keys over ``lock``'s inputs.

    ``subject`` names the lock fields the records must repeat (the firmware ``variant``, the
    kernel ``line``). Without ``builder_keys`` the grammar, the equality and the distinct key
    digests are checked; with it also each key's registration and signature. Returns the
    declared output digest.
    """

    if not isinstance(records, list) or len(records) != 2:
        raise ValueError(
            f"a {artifact} lock is declared only from exactly two build records"
        )
    for record in records:
        validate_artifact_build_record(record, artifact=artifact, signed=True)
    left, right = records
    if left["builder_public_key_sha256"] == right["builder_public_key_sha256"]:
        raise ValueError(f"the two {artifact} build records name one builder key")
    if left["output_sha256"] != right["output_sha256"]:
        raise ValueError(
            f"the two {artifact} build records disagree on the output: it is not reproduced"
        )

    def _subject(record: dict) -> dict:
        return {
            key: value
            for key, value in record.items()
            if key not in {"builder_public_key_sha256", "signature"}
        }

    if _subject(left) != _subject(right):
        raise ValueError(f"the two {artifact} build records differ")
    if left["inputs_sha256"] != artifact_inputs_sha256(lock):
        raise ValueError(f"the {artifact} build records were made over another lock")
    for name, value in (subject or {}).items():
        if left.get(name) != value:
            raise ValueError(f"the {artifact} build records name another {name}")
    if builder_keys is not None:
        for record in records:
            key = record["builder_public_key_sha256"]
            entry = builder_keys.get(key)
            if entry is None:
                raise ValueError(
                    f"a {artifact} build record names a key outside the builder registry"
                )
            try:
                verify_record_signature(
                    unsigned_artifact_record(record),
                    record["signature"],
                    entry["public_key_pem"],
                )
            except ValueError as exc:
                raise ValueError(
                    f"the {artifact} build record of builder {entry['builder_id']!r} does "
                    "not verify under its registry key"
                ) from exc
    return left["output_sha256"]


def declare_artifact_lock(
    lock: dict,
    records: list[dict],
    *,
    artifact: str,
    builder_keys: dict[str, dict],
    subject: dict | None = None,
) -> dict:
    """The declared lock: ``status: declared``, the records' output digest and the records."""

    if builder_keys is None:
        raise ValueError(
            f"declaring a {artifact} lock needs the builder registry (--builder-keys or "
            f"{BUILDER_KEYS_ENV})"
        )
    if (
        lock.get("status") != "not-declared"
        or "expected_sha256" in lock
        or lock.get("records") != []
    ):
        raise ValueError(f"the {artifact} lock is already declared or malformed")
    output = verify_artifact_declaration(
        lock, records, artifact=artifact, builder_keys=builder_keys, subject=subject
    )
    declared = dict(lock)
    declared["status"] = "declared"
    declared["expected_sha256"] = output
    declared["records"] = sorted(
        (dict(record) for record in records),
        key=lambda record: record["builder_public_key_sha256"],
    )
    return declared


def compare_records(pairs: list[tuple[dict, str]]) -> dict:
    """Compare two ``(record, record_signature)`` pairs (signatures are verified separately,
    under the builder registry: ``verify_builder_signatures``)."""

    if len(pairs) != 2:
        raise ValueError("exactly two independent build records are required")
    for pair in pairs:
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or not isinstance(pair[1], str)
            or not pair[1].strip()
        ):
            raise ValueError("each build record needs its builder signature")
    records = [record for record, _signature in pairs]
    signatures = {id(record): signature.strip() for record, signature in pairs}
    left, right = [validate_build_record(record) for record in records]
    if left["builder_id"] == right["builder_id"]:
        raise ValueError("two distinct builder_id values are required")
    if left["builder_public_key_sha256"] == right["builder_public_key_sha256"]:
        raise ValueError("two distinct builder keys are required")
    for name in ("environment_digest", "source", "build_inputs", "binding"):
        if left[name] != right[name]:
            raise ValueError(f"builders used different {name}")
    if set(left["artifacts"]) != set(right["artifacts"]):
        raise ValueError("builders must compare the same complete artifact set")
    builders = [
        {
            name: record[name]
            for name in ("builder_id", "environment_digest", "built_at")
        }
        | {"record": record, "record_signature": signatures[id(record)]}
        for record in sorted(records, key=lambda record: record["builder_id"])
    ]
    return {
        "schema": "chutes.build-reproduction.v1",
        "version": 1,
        "binding": left["binding"],
        "builders": builders,
        "matched": left["artifacts"] == right["artifacts"],
        "compared_artifacts": sorted(left["artifacts"]),
        "dev_overlays_applied": left["dev_overlays_applied"]
        or right["dev_overlays_applied"],
    }


def validate_reproduction(
    record: dict,
    *,
    builder_keys: dict[str, dict],
    comparison_public_key: Path,
    artifacts: dict | None = None,
    source_manifest_sha256: str | None = None,
    allow_dev: bool = False,
) -> dict:
    builders = record.get("builders")
    if not isinstance(builders, list) or any(
        not isinstance(item, dict)
        or "record" not in item
        or "record_signature" not in item
        for item in builders
    ):
        raise ValueError("missing reproduction builders or builder signatures")
    pairs = [(item["record"], item["record_signature"]) for item in builders]
    recomputed = compare_records(pairs)
    if recomputed != record or record["matched"] is not True:
        raise ValueError("reproduction is mismatched or inconsistent")
    verify_builder_signatures(
        pairs, builder_keys=builder_keys, comparison_public_key=comparison_public_key
    )
    if record["dev_overlays_applied"] and not allow_dev:
        raise ValueError("development reproduction is never publishable")
    build = builders[0]["record"]
    if (
        source_manifest_sha256 is not None
        and build["source"]["source_manifest_sha256"] != source_manifest_sha256
    ):
        raise ValueError("stale reproduction source manifest")
    for name, value in (artifacts or {}).items():
        if build["artifacts"].get(name) != value:
            raise ValueError(f"stale reproduction artifact: {name}")
    return record


def verify_signature(payload: Path, signature: Path, public_key: Path) -> None:
    for path in (payload, signature, public_key):
        sha256_file(path)
    subprocess.run(
        [
            "cosign",
            "verify-blob",
            "--key",
            str(public_key),
            "--signature",
            str(signature),
            "--insecure-ignore-tlog",
            str(payload),
        ],
        check=True,
        capture_output=True,
    )
