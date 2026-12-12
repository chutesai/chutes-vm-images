#!/usr/bin/env python3
"""Emit a build record from explicit locked identities and files actually present.

The record's ``binding``, ``dev_overlays_applied`` and ``artifacts`` are derived from the build's own
files and the prepared provenance (GPU: the build-binding preimage the sealed root carries; CPU: the
provenance's ``build_identity``), never declared by ``--inputs``. The declared ``source`` must agree
with the provenance.

``build_inputs.toolchain`` names the tools the build ran (reproduction_contract.CLASS_MEASURE_TOOL_KEYS);
a bare-metal TDX record's tdx-measure image digest must be build-tdx-measure.sh's ``RUST_IMAGE`` and
its commit is derived from the checkout's full history (a shallow checkout is refused).

The builder signs the canonical record with ``--signing-key``; the tool verifies the signature under
``--builder-public-key`` before it writes anything.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from reproduction_contract import (
    CPU_BINDING_SCHEMA,
    GPU_BINDING_SCHEMA,
    atomic_write,
    binding_dev_overlays_applied,
    canonical_bytes,
    digest,
    p256_spki_sha256,
    require_class_toolchain,
    sha256_file,
    validate_build_record,
    validate_toolchain,
    verify_signature,
)

# Derived, never declared by --inputs.
DERIVED_FIELDS = (
    "binding",
    "dev_overlays_applied",
    "artifacts",
    "builder_public_key_sha256",
)
# Copies of guest-image-provenance.py's GPU_BUILD_BINDING_ROOT_FILE, SERIAL_JOURNAL_DROPIN and
# DEBUG_CONSOLE_TOKEN; the two files must agree.
GPU_BUILD_BINDING_ROOT_FILE = "etc/chutes-gpu/build-binding.json"
SERIAL_JOURNAL_DROPIN = (
    "etc/systemd/journald.conf.d/99-zz-chutes-dev-serial-journal.conf"
)
DEBUG_CONSOLE_TOKEN = "console=ttyS0,115200n8"
# The script that builds tdx-measure and the digest-pinned Rust image it builds it in.
TDX_MEASURE_BUILD_SCRIPT = "guest-tools/scripts/build-tdx-measure.sh"
RUST_IMAGE_PIN = re.compile(
    r'^RUST_IMAGE="[^"@\s]+@sha256:([0-9a-f]{64})"$', re.MULTILINE
)
# The tdx-measure source: the link to the predictor, the submodule that holds it (a new pin changes
# only the submodule's commit) and the script that builds it.
TDX_MEASURE_SOURCE_PATHS = (
    "guest-tools/tdx-measure",
    "external/chutes-tdx-measure",
    TDX_MEASURE_BUILD_SCRIPT,
)


def _canonical_document(path: Path, label: str) -> tuple[dict, bytes]:
    payload = path.read_bytes()
    document = json.loads(payload)
    if not isinstance(document, dict) or canonical_bytes(document) != payload:
        raise ValueError(f"{label} must be canonical JSON: {path}")
    return document, payload


def _rootfs_entries(path: Path) -> dict:
    manifest, _ = _canonical_document(path, "the rootfs_manifest artifact")
    if manifest.get("schema") != "chutes.rootfs-manifest.v1" or not isinstance(
        manifest.get("entries"), list
    ):
        raise ValueError(
            "the rootfs_manifest artifact is not a chutes.rootfs-manifest.v1"
        )
    return {
        entry["path"]: entry
        for entry in manifest["entries"]
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    }


def gpu_binding(provenance: dict, binding_path: Path, artifacts: dict) -> dict:
    """The canonical GPU binding the build installed in its root; a diagnostic the build shows without
    a declared extra-vars overlay is refused."""

    binding, payload = _canonical_document(binding_path, "the GPU build binding")
    binding_dev_overlays_applied(binding)
    if binding["schema"] != GPU_BINDING_SCHEMA:
        raise ValueError("a GPU build record binds the GPU cache-binding preimage")
    entries = _rootfs_entries(artifacts["rootfs_manifest"])
    entry = entries.get(GPU_BUILD_BINDING_ROOT_FILE)
    if (
        entry is None
        or entry.get("type") != "file"
        or entry.get("sha256") != hashlib.sha256(payload).hexdigest()
    ):
        raise ValueError(
            f"--build-binding is not the sealed root's /{GPU_BUILD_BINDING_ROOT_FILE}"
        )
    for field in ("source_manifest_sha256", "build_inputs_sha256"):
        if binding[field] != provenance.get(field):
            raise ValueError(
                f"the GPU build binding {field} differs from the provenance"
            )
    tokens = artifacts["cmdline"].read_text(encoding="ascii").split()
    observed = SERIAL_JOURNAL_DROPIN in entries or DEBUG_CONSOLE_TOKEN in tokens
    if observed and not binding.get("extra_vars_sha256"):
        raise ValueError(
            "the build shows a dev diagnostic (serial journal or console token) but its "
            "binding declares no extra-vars overlay"
        )
    return binding


def cpu_binding(provenance: dict) -> dict:
    """The CPU binding of the prepared provenance's build identity."""

    identity = provenance.get("build_identity")
    if not isinstance(identity, dict):
        raise ValueError("a CPU build record needs provenance with a build_identity")
    return {
        "schema": CPU_BINDING_SCHEMA,
        "version": 1,
        "build_inputs_sha256": identity["build_inputs_sha256"],
        "trust_anchors_sha256": digest(identity["trust_anchors"]),
        "debug_build": provenance["build_flags"]["debug_build"],
        "dev_identity": identity["dev_identity"],
    }


def require_source_agreement(record: dict, provenance: dict, *, gpu: bool) -> None:
    """The declared source agrees with the prepared provenance wherever it names a field."""

    source = record["source"]
    pairs = [("launch_public_key_id", "launch_public_key_id")]
    if gpu:
        pairs += [
            ("launch_public_key_epoch", "launch_key_epoch"),
            ("source_manifest_sha256", "source_manifest_sha256"),
        ]
    for field, source_field in pairs:
        if field in provenance and provenance[field] != source[source_field]:
            raise ValueError(
                f"declared source {source_field} differs from the provenance"
            )
    if not gpu:
        identity = provenance["build_identity"]
        if source["commit"] != identity["source"]["commit"]:
            raise ValueError("declared source commit differs from the build identity")
        if record["build_inputs"]["lock_sha256"] != identity["build_inputs_sha256"]:
            raise ValueError("--build-lock is not the lock the build identity names")


def tdx_measure_commit(root: Path) -> str:
    """The last commit at the checkout's HEAD that touched the tdx-measure source."""

    shallow = subprocess.check_output(  # nosec B603 B607 - fixed argv
        ["git", "-C", str(root), "rev-parse", "--is-shallow-repository"], text=True
    ).strip()
    if shallow != "false":
        raise ValueError(
            "deriving tdx_measure_commit needs the checkout's full history, not a shallow clone"
        )
    commit = subprocess.check_output(  # nosec B603 B607 - fixed argv
        [
            "git",
            "-C",
            str(root),
            "log",
            "-1",
            "--format=%H",
            "HEAD",
            "--",
            *TDX_MEASURE_SOURCE_PATHS,
        ],
        text=True,
    ).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(
            "the source commit has no tdx-measure source to derive tdx_measure_commit from"
        )
    return commit


def require_tdx_measure_image(toolchain: dict, root: Path) -> None:
    """A bare-metal TDX record names the Rust image the checkout's build-tdx-measure.sh pins and
    the commit of the checkout's tdx-measure source."""

    if "tdx_measure_image_digest" not in toolchain:
        return
    script = root / TDX_MEASURE_BUILD_SCRIPT
    sha256_file(script)
    pins = RUST_IMAGE_PIN.findall(script.read_text(encoding="utf-8"))
    if len(pins) != 1:
        raise ValueError(
            f"{TDX_MEASURE_BUILD_SCRIPT} pins no single RUST_IMAGE digest at the source commit"
        )
    if toolchain["tdx_measure_image_digest"] != pins[0]:
        raise ValueError(
            "toolchain.tdx_measure_image_digest is not the Rust image digest "
            f"{TDX_MEASURE_BUILD_SCRIPT} pins at the source commit ({pins[0]})"
        )
    derived = tdx_measure_commit(root)
    if toolchain["tdx_measure_commit"] != derived:
        raise ValueError(
            "toolchain.tdx_measure_commit is not the last commit that touched "
            f"{' or '.join(TDX_MEASURE_SOURCE_PATHS)} at the source commit ({derived})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Complete build record identities; no guessed source/toolchain defaults",
    )
    parser.add_argument(
        "--artifact",
        action="append",
        required=True,
        help="NAME=PATH; verity_roothash reads the sidecar value",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--generated-allowlist", type=Path, required=True)
    parser.add_argument("--build-lock", type=Path, required=True)
    parser.add_argument("--base-image", type=Path, required=True)
    parser.add_argument(
        "--build-binding",
        type=Path,
        help="GPU: the canonical binding preimage the build installed in its root",
    )
    parser.add_argument(
        "--signing-key", type=Path, required=True, help="this builder's own cosign key"
    )
    parser.add_argument(
        "--builder-public-key",
        type=Path,
        required=True,
        help="this builder's P-256 public key (PEM), as registered",
    )
    parser.add_argument("--signature-output", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.inputs.read_bytes())
    declared = sorted(field for field in DERIVED_FIELDS if field in record)
    if declared:
        raise ValueError(
            f"--inputs must not declare {declared}: they are derived from the build's artifacts"
        )
    root = args.repository_root.resolve(strict=True)
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != record["source"]["commit"]:
        raise ValueError("builder checkout differs from declared source commit")
    if subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    ).strip():
        raise ValueError(
            "clean independent build requires a clean source checkout; keep outputs outside it"
        )
    for field, path in (
        ("source_manifest_sha256", args.source_manifest),
        ("generated_allowlist_sha256", args.generated_allowlist),
    ):
        if record["source"][field] != sha256_file(path):
            raise ValueError(f"source {field} differs from the actual builder input")
    for field, path in (
        ("lock_sha256", args.build_lock),
        ("base_image_sha256", args.base_image),
    ):
        if record["build_inputs"][field] != sha256_file(path):
            raise ValueError(f"build {field} differs from the actual builder input")
    artifacts = {}
    paths = {}
    for specification in args.artifact:
        name, path = specification.split("=", 1)
        if name in artifacts:
            raise ValueError(f"duplicate artifact: {name}")
        file = Path(path)
        checksum = sha256_file(file)
        paths[name] = file
        artifacts[name] = (
            file.read_text(encoding="ascii").strip()
            if name == "verity_roothash"
            else checksum
        )
    if "provenance" not in paths:
        raise ValueError("the prepared provenance is a required artifact")
    provenance, _ = _canonical_document(paths["provenance"], "the provenance artifact")
    gpu = provenance.get("role") == "gpu"
    if gpu:
        if args.build_binding is None:
            raise ValueError("a GPU build record requires --build-binding")
        for name in ("rootfs_manifest", "cmdline"):
            if name not in paths:
                raise ValueError(f"a GPU build record requires the {name} artifact")
        binding = gpu_binding(provenance, args.build_binding, paths)
    else:
        if args.build_binding is not None:
            raise ValueError("--build-binding is a GPU input; CPU bindings are derived")
        binding = cpu_binding(provenance)
    require_source_agreement(record, provenance, gpu=gpu)
    toolchain = validate_toolchain(record["build_inputs"]["toolchain"])
    require_class_toolchain(toolchain, provenance)
    require_tdx_measure_image(toolchain, root)
    record["artifacts"] = artifacts
    record["binding"] = binding
    record["dev_overlays_applied"] = binding_dev_overlays_applied(binding)
    sha256_file(args.builder_public_key)
    record["builder_public_key_sha256"] = p256_spki_sha256(
        args.builder_public_key.read_text(encoding="ascii"), "--builder-public-key"
    )
    payload = canonical_bytes(validate_build_record(record))
    sha256_file(args.signing_key)
    with tempfile.TemporaryDirectory(prefix="chutes-build-record-") as scratch:
        unsigned = Path(scratch) / "record.json"
        signature = Path(scratch) / "record.sig"
        unsigned.write_bytes(payload)
        subprocess.run(  # nosec B603 B607 - fixed argv
            [
                "cosign",
                "sign-blob",
                "--yes",
                "--tlog-upload=false",
                "--key",
                str(args.signing_key),
                "--output-signature",
                str(signature),
                str(unsigned),
            ],
            check=True,
            capture_output=True,
        )
        try:
            verify_signature(unsigned, signature, args.builder_public_key)
        except subprocess.CalledProcessError as exc:
            raise ValueError(
                "--signing-key does not sign for --builder-public-key"
            ) from exc
        atomic_write(args.signature_output, signature.read_bytes())
    atomic_write(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
