#!/usr/bin/env python3
"""Offline CPU/storage finalization gate for two complete clean build records.

Build with cpu-tee-vm.yml, prepare canonical provenance with --prepare-only, record each
independent output, compare and sign with reproduction-record.py, then finalize here. This tool
never starts a VM or publishes a release.

A development reproduction is refused unless --allow-development is given; every other check still
applies, and the signed provenance keeps dev_identity: true and is never publishable. finalize reads
each input once into a private directory, so a file replaced after a check is never signed.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import tempfile
from pathlib import Path
from reproduction_contract import (
    atomic_write,
    canonical_bytes,
    load_builder_keys,
    sha256_file,
    validate_reproduction,
    verify_signature,
)

DEVELOPMENT_ONLY = "--allow-development finalizes only a development reproduction"
BINDING_MISMATCH = (
    "the reproduction's binding is not the prepared provenance's own CPU binding "
    "(build-record.py cpu_binding)"
)
SCRIPTS = Path(__file__).resolve().parent


def provenance_cpu_binding(provenance: dict) -> dict:
    """The prepared provenance's own CPU binding (``build-record.py``'s ``cpu_binding``); used only
    under --allow-development."""

    spec = importlib.util.spec_from_file_location(
        "_cpu_finalize_build_record", SCRIPTS / "build-record.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPTS / 'build-record.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cpu_binding(provenance)


def require_development(reproduction: dict, provenance: dict) -> None:
    """--allow-development signs only a development provenance (``build_identity.dev_identity``)
    of a development reproduction (``dev_overlays_applied``) of this build (its ``binding`` is byte
    for byte the provenance's own CPU binding)."""

    identity = provenance.get("build_identity")
    if (
        reproduction.get("dev_overlays_applied") is not True
        or not isinstance(identity, dict)
        or identity.get("dev_identity") is not True
    ):
        raise ValueError(
            f"{DEVELOPMENT_ONLY} (the reproduction must record dev_overlays_applied: true "
            "and the prepared provenance build_identity.dev_identity: true)"
        )
    try:
        own = canonical_bytes(provenance_cpu_binding(provenance))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{DEVELOPMENT_ONLY} of this provenance ({BINDING_MISMATCH})"
        ) from exc
    binding = reproduction.get("binding")
    if not isinstance(binding, dict) or canonical_bytes(binding) != own:
        raise ValueError(f"{DEVELOPMENT_ONLY} of this provenance ({BINDING_MISMATCH})")


def read_input(path: Path) -> bytes:
    """One read of a regular non-symlink input (``O_NOFOLLOW``; ``O_NONBLOCK`` refuses a FIFO).
    Every later check and the signature use these bytes, never the path again."""

    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"expected a regular non-symlink input: {path}") from exc
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValueError(f"expected a regular non-symlink input: {path}")
    with os.fdopen(descriptor, "rb") as handle:
        return handle.read()


def canonical_document(raw: bytes) -> dict:
    """``reproduction_contract.load_document``'s rule over bytes already read."""

    value = json.loads(raw)
    if not isinstance(value, dict) or canonical_bytes(value) != raw:
        raise ValueError("evidence must be canonical ASCII JSON plus newline")
    return value


def private_copy(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def finalize(
    *,
    image: Path,
    provenance: Path,
    reproduction: Path,
    reproduction_signature: Path,
    public_key: Path,
    builder_keys: Path,
    signing_key: Path,
    signature_output: Path,
    allow_development: bool = False,
) -> None:
    with tempfile.TemporaryDirectory(prefix="cpu-finalize-") as scratch:
        private = Path(scratch)
        # The signature check and the parse read the same private bytes.
        reproduction_bytes = read_input(reproduction)
        checked_reproduction = private_copy(
            private / "reproduction.json", reproduction_bytes
        )
        comparison_key = private_copy(
            private / "comparison.pub", read_input(public_key)
        )
        verify_signature(checked_reproduction, reproduction_signature, comparison_key)
        document = canonical_document(reproduction_bytes)
        registry = load_builder_keys(builder_keys)
        image_sha256 = sha256_file(image)
        provenance_bytes = read_input(provenance)
        # Both builder records verify under the registry, neither under the comparison key.
        record = validate_reproduction(
            document,
            builder_keys=registry,
            comparison_public_key=comparison_key,
            artifacts={
                "qcow2": image_sha256,
                "provenance": hashlib.sha256(provenance_bytes).hexdigest(),
            },
            allow_dev=allow_development,
        )
        doc = canonical_document(provenance_bytes)
        if doc.get("image", {}).get("sha256") != image_sha256:
            raise ValueError("prepared provenance does not bind the current image")
        if allow_development:
            require_development(record, doc)
        sha256_file(signing_key)
        # cosign signs the private copy of the checked provenance bytes.
        checked_provenance = private_copy(private / "provenance.json", provenance_bytes)
        temporary_signature = private / "provenance.sig"
        subprocess.run(
            [
                "cosign",
                "sign-blob",
                "--yes",
                "--tlog-upload=false",
                "--key",
                str(signing_key),
                "--output-signature",
                str(temporary_signature),
                str(checked_provenance),
            ],
            check=True,
        )
        atomic_write(signature_output, temporary_signature.read_bytes())


def main() -> int:
    # No prefix abbreviation: only the exact --allow-development opts in.
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("finalize",))
    for name in (
        "image",
        "provenance",
        "reproduction",
        "reproduction-signature",
        "public-key",
        "builder-keys",
        "signing-key",
        "signature-output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--allow-development",
        action="store_true",
        help=(
            "development only (default off; development qualification builds): finalize a "
            "matched development reproduction whose prepared provenance carries "
            "build_identity.dev_identity: true and whose binding is that provenance's own "
            "CPU binding, every other check kept; the signed provenance keeps "
            "dev_identity: true and is never publishable"
        ),
    )
    args = vars(parser.parse_args())
    args.pop("stage")
    finalize(**args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
