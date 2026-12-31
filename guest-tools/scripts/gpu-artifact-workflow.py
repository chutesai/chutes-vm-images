#!/usr/bin/env python3
"""Fail-closed stages that build, predict, qualify and sign a GPU guest artifact.

Stages: ``source`` (pipeline source manifest), ``build`` (Ansible image build), ``predict``
(TDX measurement prediction), ``snp-predict`` (SEV-SNP launch digests), ``capture`` and
``evidence`` (hardware evidence), ``qualify`` (signed static qualification), ``reproduce``
(compare signed reproduction records) and ``finalize`` (signed provenance).

``--tee-type sev-snp`` (default ``tdx``) selects the bare-metal SEV-SNP GPU image: the
``gpu-snp-<version>.json`` lock, ``inventory.snp-vms-gpu.yml``, one ``snp-measure.py`` launch digest
per active shape, captured SNP reports and provenance v5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import runpy
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# The release label of the GPU guest: the image, its two build-input locks and every measurement name it.
CURRENT_GPU_VERSION = "1.15.0"
SNP_PREDICTION_ENVIRONMENTS_SCHEMA = "chutes.gpu-snp-prediction-environments"
# Every variable ``build_stage`` passes itself; later extra-vars win, so an overlay may not set one.
PIPELINE_ARGUMENT_KEYS = frozenset(
    {
        "chutes_validator_ca_src",
        "chutes_validator_pubkey_src",
        "chutes_cosign_pubkey_src",
        "gpu_launch_key_epoch",
        "gpu_pipeline_phase",
        "gpu_build_inputs_manifest_src",
        "no_cache",
        "gpu_build_binding_sha256",
        "gpu_build_binding_src",
        # The GPU line version gpu-tee-vm.yml asserts (group_vars/all.yml reads the CPU line's VERSION).
        "vm_version",
        # From --kernel-bzimage, --python-archive and --nvevidence-python-archive.
        "guest_kernel_bzimage_src",
        "guest_python_archive_src",
        "nvevidence_python_archive_src",
        # The development checkpoint's -e values (--dev-build-checkpoint, --dev-record-key); not in the binding.
        "build_checkpoint",
        "provenance_cosign_key_src",
    }
)
# Values the CPython archive digest checks derive (set_fact, register); an overlay could replace the
# value a check compares, so overlays may not set them (the first play refuses them from any source).
DERIVED_DIGEST_KEYS = frozenset(
    {
        "guest_python_expected_sha256",
        "guest_python_archive",
        "nvevidence_python_expected_sha256",
        "nvevidence_python_archive",
    }
)
# The owner composition: ``build_stage`` passes it after the overlays on --owner-vm builds only; a
# managed build's overlay may not set it (its binding would record no owner application).
OWNER_COMPOSITION_KEYS = frozenset(
    {
        "chutes_byovm",
        "build_env",
        "chutes_vm_application_src",
        "chutes_vm_application_sha256",
        "chutes_vm_application_entrypoint",
        "chutes_vm_api_ca_src",
        "chutes_vm_launch_key_id",
        "chutes_vm_launch_key_epoch",
    }
)
# Paths the first play binds to this checkout; an overlay may not set them.
BOUND_PATH_KEYS = frozenset({"repo_root", "guest_kernel_lock_path"})
# A Jinja template in an overlay key or value could resolve differently in a later play, so overlays
# holding these markers are refused (the first play applies the same markers to every -e).
TEMPLATE_MARKERS = ("{{", "{%", "{#", "#jinja2:")


def _holds_template(value: object) -> bool:
    """Whether an overlay key or value holds one of ``TEMPLATE_MARKERS`` at any depth."""

    if isinstance(value, dict):
        return any(
            _holds_template(key) or _holds_template(item) for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_holds_template(item) for item in value)
    text = value if isinstance(value, str) else str(value)
    return any(marker in text for marker in TEMPLATE_MARKERS)


def _tee_type(args: argparse.Namespace) -> str:
    tee_type = getattr(args, "tee_type", None) or "tdx"
    if tee_type not in {"tdx", "sev-snp"}:
        raise ValueError("--tee-type must be tdx or sev-snp")
    return tee_type


def _build_input_lock_name(tee_type: str) -> str:
    """The committed build-input lock of the TEE's image (both name the same inputs)."""

    prefix = "gpu-snp" if tee_type == "sev-snp" else "gpu"
    return f"{prefix}-{CURRENT_GPU_VERSION}.json"


def _run(argv: list[str], cwd: Path = REPO) -> None:
    subprocess.run(argv, cwd=cwd, check=True)  # nosec B603


def _regular(path: Path, label: str) -> Path:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{label} must be one regular non-symlink file: {path}")
    return path


def _canonical_bytes(value: dict) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extra_vars_overlays(args: argparse.Namespace) -> list[Path]:
    """Optional extra-vars overlay files for ``build`` (development posture only).

    Each is a regular file holding a YAML mapping that sets none of ``PIPELINE_ARGUMENT_KEYS``,
    ``DERIVED_DIGEST_KEYS`` or ``BOUND_PATH_KEYS`` and holds no Jinja template (``TEMPLATE_MARKERS``).
    Its digest enters the build binding.
    """

    import yaml  # type: ignore[import-untyped]  # PyYAML: a `build` build-host prerequisite

    overlays = []
    for path in getattr(args, "extra_vars_files", None) or []:
        overlay = _regular(path, "extra-vars overlay").resolve()
        document = yaml.safe_load(overlay.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError(f"extra-vars overlay must be a YAML mapping: {overlay}")
        forbidden = sorted(set(document) & PIPELINE_ARGUMENT_KEYS)
        if forbidden:
            raise ValueError(
                f"extra-vars overlay {overlay} sets pipeline arguments {forbidden}; "
                "an overlay never re-points the build's own -e arguments"
            )
        derived = sorted(set(document) & DERIVED_DIGEST_KEYS)
        if derived:
            raise ValueError(
                f"extra-vars overlay {overlay} sets {derived}, which the CPython archive "
                "digest checks derive themselves; an overlay never replaces a digest check's value"
            )
        bound = sorted(set(document) & BOUND_PATH_KEYS)
        if bound:
            raise ValueError(
                f"extra-vars overlay {overlay} sets {bound}, which gpu-tee-vm.yml's first play "
                "binds to this checkout; an overlay never re-points them"
            )
        templated = sorted(
            str(key)
            for key, value in document.items()
            if _holds_template(key) or _holds_template(value)
        )
        if templated:
            raise ValueError(
                f"extra-vars overlay {overlay} sets {templated} to a Jinja template, which Ansible "
                "resolves anew in each task that reads it; an overlay holds literal values only"
            )
        overlays.append(overlay)
    return overlays


def _refuse_managed_owner_composition(overlays: list[Path]) -> None:
    """A managed build (no --owner-vm) refuses an overlay that sets any of
    ``OWNER_COMPOSITION_KEYS``; only --owner-vm selects the owner composition and passes it itself.
    """

    import yaml  # type: ignore[import-untyped]  # PyYAML: a `build` build-host prerequisite

    for overlay in overlays:
        document = yaml.safe_load(overlay.read_text(encoding="utf-8"))
        composition = sorted(set(document) & OWNER_COMPOSITION_KEYS)
        if composition:
            raise ValueError(
                f"extra-vars overlay {overlay} sets the owner composition {composition} on a managed "
                "build; only --owner-vm selects an owner build, and passes its composition itself"
            )


def _owner_build_inputs(args: argparse.Namespace) -> dict:
    application = getattr(args, "application_dir", None)
    entrypoint = getattr(args, "application_entrypoint", None)
    if not getattr(args, "owner_vm", False):
        if application is not None or entrypoint is not None:
            raise ValueError("application inputs require explicit --owner-vm")
        return {}
    if application is None or not isinstance(entrypoint, str):
        raise ValueError("--owner-vm requires application directory and entrypoint")
    if not re.fullmatch(r"/opt/application/[A-Za-z0-9_./-]{1,768}", entrypoint) or any(
        part in {"", ".", ".."} for part in entrypoint.split("/")[1:]
    ):
        raise ValueError("owner application entrypoint must be canonical")
    validator = runpy.run_path(
        str(
            REPO
            / "ansible/guest/roles/chutes-vm-guest/files/validate-application-entrypoint.py"
        )
    )
    digest = validator["application_tree_sha256"](application)
    relative = entrypoint.removeprefix("/opt/application/")
    _regular(application / relative, "owner application entrypoint")
    return {
        "chutes_byovm": True,
        "build_env": "gpu-byovm",
        "chutes_vm_application_src": str(application.absolute()),
        "chutes_vm_application_sha256": digest,
        "chutes_vm_application_entrypoint": entrypoint,
    }


def _gpu_build_binding_document(
    args: argparse.Namespace, *, owner_inputs: dict | None = None
) -> dict:
    """The canonical binding preimage (``chutes.gpu-build-cache-binding`` v1); the
    build installs it in the measured root (/etc/chutes-gpu/build-binding.json)."""

    source_manifest = _regular(args.source_manifest, "pipeline source manifest")
    build_inputs = _regular(args.build_inputs, "resolved build-input manifest")
    binding = {
        "schema": "chutes.gpu-build-cache-binding",
        "version": 1,
        "source_manifest_sha256": _sha256_file(source_manifest),
        "build_inputs_sha256": _sha256_file(build_inputs),
    }
    overlays = _extra_vars_overlays(args)
    if overlays:
        # Absent without overlays: a publishable build's binding names only its
        # source manifest and build inputs.
        binding["extra_vars_sha256"] = [_sha256_file(path) for path in overlays]
    owner = _owner_build_inputs(args) if owner_inputs is None else owner_inputs
    if owner:
        binding["owner_application"] = {
            "sha256": owner["chutes_vm_application_sha256"],
            "entrypoint": owner["chutes_vm_application_entrypoint"],
        }
    return binding


def _gpu_build_binding(
    args: argparse.Namespace, *, owner_inputs: dict | None = None
) -> str:
    """The binding digest the checkpoint markers and ``gpu_build_binding_sha256`` carry."""

    return hashlib.sha256(
        _canonical_bytes(_gpu_build_binding_document(args, owner_inputs=owner_inputs))
    ).hexdigest()


def _write_gpu_build_binding_preimage(args: argparse.Namespace, binding: dict) -> Path:
    """Write the canonical preimage next to the source manifest."""

    path = (
        args.source_manifest.resolve().parent
        / f"gpu-{CURRENT_GPU_VERSION}.build-binding.json"
    )
    payload = _canonical_bytes(binding)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with open(descriptor, "wb") as handle:
            handle.write(payload)
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def _verify_pipeline_source_manifest(args: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory(prefix="gpu-source-manifest-") as temporary:
        regenerated = Path(temporary) / "source-manifest.json"
        _run(
            [
                sys.executable,
                str(REPO / "guest-tools/scripts/gpu-source-manifest.py"),
                "--root",
                str(REPO),
                "--build-inputs",
                str(args.build_inputs.resolve()),
                "--generated-artifact",
                f"generated/gpu-build-inputs.json={args.build_inputs.resolve()}",
                "--launch-public-key",
                str(args.launch_public_key.resolve()),
                "--launch-key-epoch",
                str(args.launch_key_epoch),
                "--output",
                str(regenerated),
            ]
        )
        if regenerated.read_bytes() != args.source_manifest.resolve().read_bytes():
            raise ValueError(
                "source manifest was not generated from the current pipeline inputs"
            )


def _reject_stale_gpu_checkpoints(binding: str, *, build_env: str = "gpu") -> None:
    cache_dir = REPO / "out/image" / build_env
    if not cache_dir.exists():
        return
    for checkpoint in sorted(cache_dir.glob("*.qcow2")):
        if not checkpoint.name.endswith(("-prepared.qcow2", "-gpu.qcow2")):
            continue
        marker = Path(f"{checkpoint}.gpu-build-binding.sha256")
        if (
            not marker.is_file()
            or marker.is_symlink()
            or marker.read_text(encoding="ascii") != f"{binding}\n"
        ):
            raise ValueError(
                f"stale or unbound GPU checkpoint must not be reused: {checkpoint}"
            )


def source_stage(args: argparse.Namespace) -> None:
    """The resolved build inputs are the committed lock byte for byte. The GPU admin tools belong to
    L0 (the host image), so the guest source stage bundles none.
    """

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    base_lock = (
        REPO / "guest-tools/build-inputs" / _build_input_lock_name(_tee_type(args))
    )
    resolved_build_inputs = (
        output / f"gpu-{CURRENT_GPU_VERSION}.resolved-build-inputs.json"
    )
    resolved_build_inputs.write_bytes(
        _regular(base_lock, "committed build-input lock").read_bytes()
    )
    _run(
        [
            sys.executable,
            str(REPO / "guest-tools/scripts/gpu-source-manifest.py"),
            "--root",
            str(REPO),
            "--build-inputs",
            str(resolved_build_inputs),
            "--generated-artifact",
            f"generated/gpu-build-inputs.json={resolved_build_inputs.resolve()}",
            "--launch-public-key",
            str(_regular(args.launch_public_key, "launch public key")),
            "--launch-key-epoch",
            str(args.launch_key_epoch),
            "--output",
            str(output / f"gpu-{CURRENT_GPU_VERSION}.source-manifest.json"),
        ]
    )


def _build_input_files(args: argparse.Namespace, *, owner_vm: bool) -> list[str]:
    """The build's out-of-tree files as ``-e`` pipeline variables.

    Every build supplies the CPython 3.13 archive of the guest runtime (``--python-archive``) and the
    CPython 3.12 archive of the NVIDIA evidence runtime (``--nvevidence-python-archive``); a managed
    build also supplies the class kernel lock's reproduced bzImage (``--kernel-bzimage``), which an
    owner build refuses (it keeps the archive kernel). The roles check each digest against the class
    lock or the owner's digests.
    """

    files = [
        ("python_archive", "--python-archive", "guest_python_archive_src"),
        (
            "nvevidence_python_archive",
            "--nvevidence-python-archive",
            "nvevidence_python_archive_src",
        ),
    ]
    kernel = getattr(args, "kernel_bzimage", None)
    if owner_vm:
        if kernel is not None:
            raise ValueError(
                "--kernel-bzimage is for managed builds; an owner VM build keeps the archive kernel"
            )
    else:
        files.insert(
            0, ("kernel_bzimage", "--kernel-bzimage", "guest_kernel_bzimage_src")
        )
    argv = []
    for attribute, option, variable in files:
        path = getattr(args, attribute, None)
        if path is None:
            raise ValueError(f"{option} is required for this build")
        argv += ["-e", f"{variable}={_regular(path, option).resolve()}"]
    return argv


def _dev_build_checkpoint(args: argparse.Namespace) -> list[str]:
    """``--dev-build-checkpoint --dev-record-key FILE`` (development only): ``-e build_checkpoint=dev``
    and ``-e provenance_cosign_key_src=FILE`` (the key that signs a hit's dev build record). Neither
    enters the binding, so the measured root is the same either way. Refused for owner and SEV-SNP
    builds and for either flag alone."""

    mode = bool(getattr(args, "dev_build_checkpoint", False))
    key = getattr(args, "dev_record_key", None)
    if not mode and key is None:
        return []
    if not mode or key is None:
        raise ValueError(
            "--dev-build-checkpoint and --dev-record-key go together (the hit's dev build record is "
            "signed with that key)"
        )
    if getattr(args, "owner_vm", False):
        raise ValueError("--dev-build-checkpoint is refused for owner VM builds")
    if _tee_type(args) != "tdx":
        raise ValueError(
            "--dev-build-checkpoint is for the TDX platform image (SEV-SNP GPU is refused)"
        )
    return [
        "-e",
        "build_checkpoint=dev",
        "-e",
        f"provenance_cosign_key_src={_regular(key, '--dev-record-key').resolve()}",
    ]


def build_stage(args: argparse.Namespace) -> None:
    for path, label in (
        (args.validator_ca, "validator CA"),
        (args.launch_public_key, "launch public key"),
        (args.cosign_public_key, "cosign public key"),
        (args.build_inputs, "resolved build-input manifest"),
    ):
        _regular(path, label)
    _verify_pipeline_source_manifest(args)
    overlays = _extra_vars_overlays(args)
    if not getattr(args, "owner_vm", False):
        _refuse_managed_owner_composition(overlays)
    snp = _tee_type(args) == "sev-snp"
    if snp and getattr(args, "owner_vm", False):
        raise ValueError("owner VM builds are TDX-only")
    dev_checkpoint = _dev_build_checkpoint(args)
    input_files = _build_input_files(args, owner_vm=getattr(args, "owner_vm", False))
    owner = _owner_build_inputs(args)
    binding_document = _gpu_build_binding_document(args, owner_inputs=owner)
    binding = hashlib.sha256(_canonical_bytes(binding_document)).hexdigest()
    if owner:
        _reject_stale_gpu_checkpoints(binding, build_env="gpu-byovm")
        source = json.loads(args.source_manifest.read_bytes())
        key_id = source.get("launch_public_key_id")
        if not isinstance(key_id, str) or not re.fullmatch(r"[0-9a-f]{64}", key_id):
            raise ValueError("owner build requires the verified launch key identity")
        owner.update(
            chutes_vm_api_ca_src=str(args.validator_ca.resolve()),
            chutes_vm_launch_key_id=key_id,
            chutes_vm_launch_key_epoch=args.launch_key_epoch,
        )
    elif snp:
        _reject_stale_gpu_checkpoints(binding, build_env="gpu-snp")
    else:
        _reject_stale_gpu_checkpoints(binding)
    binding_path = _write_gpu_build_binding_preimage(args, binding_document)
    _run(
        [
            "ansible-playbook",
            "-i",
            "inventory.snp-vms-gpu.yml" if snp else "inventory.tdx-vms-gpu.yml",
            "playbooks/gpu-byovm.yml" if owner else "playbooks/gpu-tee-vm.yml",
            "-e",
            f"chutes_validator_ca_src={args.validator_ca.resolve()}",
            "-e",
            f"chutes_validator_pubkey_src={args.launch_public_key.resolve()}",
            "-e",
            f"chutes_cosign_pubkey_src={args.cosign_public_key.resolve()}",
            "-e",
            f"gpu_launch_key_epoch={args.launch_key_epoch}",
            "-e",
            "gpu_pipeline_phase=build",
            "-e",
            f"vm_version={CURRENT_GPU_VERSION}",
            "-e",
            f"gpu_build_inputs_manifest_src={args.build_inputs.resolve()}",
            "-e",
            "no_cache=true",
            *input_files,
            "-e",
            f"gpu_build_binding_src={binding_path}",
            "-e",
            f"gpu_build_binding_sha256={binding}",
            *dev_checkpoint,
            # The owner inputs follow the overlays, so an overlay cannot select another application.
            *[argument for path in overlays for argument in ("-e", f"@{path}")],
            *(["-e", json.dumps(owner, sort_keys=True)] if owner else []),
        ],
        cwd=REPO / "ansible/guest",
    )


def _expected_platform_measurement_names(
    tee_type: str = "tdx", processor_model: str | None = None
) -> list[str]:
    sys.path.insert(0, str(REPO / "host-tools" / "scripts"))
    try:
        from chutes.guest.gpu_tdx_profiles import (
            load_gpu_platform_profile_contract,
            load_gpu_platform_profile_contract_for_tee,
        )
    finally:
        sys.path.remove(str(REPO / "host-tools" / "scripts"))
    if tee_type == "sev-snp":
        provenance = _provenance_module()
        if processor_model not in provenance.SNP_GPU_PROCESSOR_MODELS:
            raise ValueError("SEV-SNP GPU names require an admitted processor model")
        contract = load_gpu_platform_profile_contract_for_tee("sev-snp")
        return [
            provenance.snp_gpu_measurement_name(
                processor_model, CURRENT_GPU_VERSION, profile.profile_id, shape.shape_id
            )
            for profile in contract.profiles
            if profile.status == "active"
            for shape in profile.shapes
        ]
    contract = load_gpu_platform_profile_contract()
    return [
        f"gpu-baremetal-tdx-{CURRENT_GPU_VERSION}-{profile.profile_id}-{shape.shape_id}-platform"
        for profile in contract.profiles
        if profile.status == "active"
        for shape in profile.shapes
    ]


def _provenance_module():
    """The provenance tool (its v5 rules: names, family, launch contract, prediction loader)."""

    import importlib.util

    path = REPO / "guest-tools/scripts/guest-image-provenance.py"
    spec = importlib.util.spec_from_file_location("_gpu_workflow_guest_image_provenance", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evidence_stage(args: argparse.Namespace) -> None:
    prediction = json.loads(_regular(args.prediction, "prediction").read_text())
    names = [entry["name"] for entry in prediction.get("measurements", [])]
    if _tee_type(args) == "sev-snp":
        if prediction.get("schema_version") != 5 or names != (
            _expected_platform_measurement_names(
                "sev-snp", prediction.get("processor_model")
            )
        ):
            raise ValueError(
                "SEV-SNP GPU evidence stage requires the complete platform profile/shape "
                "matrix"
            )
        for name in names:
            _regular(args.evidence_dir / f"{name}.report", f"{name} report")
        _run(
            [
                sys.executable,
                str(REPO / "guest-tools/scripts/gpu-evidence.py"),
                "--tee-type",
                "sev-snp",
                "--prediction",
                str(args.prediction.resolve()),
                "--evidence-dir",
                str(args.evidence_dir.resolve()),
                "--output",
                str((args.evidence_dir / "verified-evidence.json").resolve()),
            ]
        )
        return
    if names != _expected_platform_measurement_names():
        raise ValueError(
            "GPU evidence stage requires the complete platform profile/shape matrix"
        )
    for name in names:
        for suffix in ("quote", "ccel"):
            _regular(args.evidence_dir / f"{name}.{suffix}", f"{name} {suffix}")
    _run(
        [
            sys.executable,
            str(REPO / "guest-tools/scripts/gpu-evidence.py"),
            "--prediction",
            str(args.prediction.resolve()),
            "--evidence-dir",
            str(args.evidence_dir.resolve()),
            "--output",
            str((args.evidence_dir / "verified-evidence.json").resolve()),
        ]
    )


def capture_stage(args: argparse.Namespace) -> None:
    _regular(args.prediction, "prediction")
    _regular(args.cert, "attestation certificate")
    tee = ["--tee-type", "sev-snp"] if _tee_type(args) == "sev-snp" else []
    _run(
        [
            sys.executable,
            str(REPO / "guest-tools/scripts/gpu-hardware-capture.py"),
            "--prediction",
            str(args.prediction.resolve()),
            "--measurement-name",
            args.measurement_name,
            "--cert",
            str(args.cert.resolve()),
            "--output",
            str(args.output.resolve()),
            *tee,
        ]
    )


def _require_managed_gpu_image(image: Path) -> None:
    marker = Path(f"{image}.build-mode")
    if marker.exists() or marker.is_symlink():
        raise ValueError(
            "owner VM build outputs are not managed GPU release artifacts; "
            "use chutes vm measure/sign/register/upload/publish"
        )


def predict_stage(args: argparse.Namespace) -> None:
    _require_managed_gpu_image(args.image)
    required = (
        args.image,
        args.kernel,
        args.initrd,
        args.roothash,
        args.rtmr3_platform,
        args.tdx_measure,
        args.launch_environments,
    )
    for path in required:
        _regular(path, "predictor input")
    if not args.metadata_dir.is_dir():
        raise ValueError("offline prediction requires real per-shape QEMU metadata")
    _run(predictor_command(args))


def predictor_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        str(REPO / "guest-tools/scripts/tdx-predict-measurements.py"),
        "--role",
        "gpu",
        "--version",
        CURRENT_GPU_VERSION,
        "--image",
        str(args.image.resolve()),
        "--kernel",
        str(args.kernel.resolve()),
        "--initrd",
        str(args.initrd.resolve()),
        "--verity-roothash",
        str(args.roothash.resolve()),
        "--gpu-rtmr3-platform",
        str(args.rtmr3_platform.resolve()),
        "--tdx-measure-binary",
        str(args.tdx_measure.resolve()),
        "--gpu-metadata-dir",
        str(args.metadata_dir.resolve()),
        "--gpu-launch-environments",
        str(args.launch_environments.resolve()),
        "--output",
        str(args.output.resolve()),
    ]


def _snp_measure(
    args: argparse.Namespace, *, vcpus: int, vcpu_type: str, append: str
) -> str:
    """One offline SEV-SNP launch digest through the lock-checked wrapper."""

    command = [
        sys.executable,
        str(REPO / "guest-tools/scripts/snp-measure.py"),
        "--tool",
        str(args.snp_measure_tool),
        "--tool-lock",
        str(args.snp_measure_tool_lock.resolve()),
        "--ovmf",
        str(args.ovmf.resolve()),
        "--vcpus",
        str(vcpus),
        "--vcpu-type",
        vcpu_type,
        "--vmm-type",
        "QEMU",
        "--kernel",
        str(args.kernel.resolve()),
        "--initrd",
        str(args.initrd.resolve()),
        "--append",
        append,
    ]
    result = subprocess.run(  # nosec B603
        command, cwd=REPO, check=True, capture_output=True, text=True
    )
    measurement = result.stdout.strip()
    if not re.fullmatch(r"[0-9A-F]{96}", measurement):
        raise ValueError(f"snp-measure.py returned no launch digest for {vcpus} vCPUs")
    return measurement


def _snp_launch_environments(
    path: Path, profiles: list, launch_contract: dict
) -> list[dict]:
    """The public v5 launch environments from the SEV-SNP GPU host's QEMU and firmware."""

    document = json.loads(_regular(path, "SEV-SNP launch environments").read_text())
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", "version", "profiles"}
        or document["schema"] != SNP_PREDICTION_ENVIRONMENTS_SCHEMA
        or document["version"] != 1
        or not isinstance(document["profiles"], list)
        or len(document["profiles"]) != len(profiles)
    ):
        raise ValueError(
            "SEV-SNP prediction requires launch environments covering every active "
            "platform profile"
        )
    keys = {
        "profile_id",
        "qemu_binary",
        "firmware",
        "firmware_filename",
        "qemu_package",
        "qemu_package_version",
        "machine_type",
        "cpu",
    }
    environments = []
    for profile, item in zip(profiles, document["profiles"], strict=True):
        if (
            not isinstance(item, dict)
            or set(item) != keys
            or item["profile_id"] != profile.profile_id
            or any(not isinstance(item[key], str) or not item[key] for key in keys)
        ):
            raise ValueError("SEV-SNP launch environments are incomplete or reordered")
        qemu_binary = _regular(Path(item["qemu_binary"]), "SEV-SNP GPU QEMU binary")
        firmware = _regular(Path(item["firmware"]), "SEV-SNP GPU firmware")
        if _sha256_file(firmware) != launch_contract["firmware_sha256"]:
            raise ValueError("SEV-SNP GPU firmware differs from the launch contract")
        environments.append(
            {
                "profile_id": profile.profile_id,
                "firmware_filename": item["firmware_filename"],
                "firmware_sha256": launch_contract["firmware_sha256"],
                "qemu_binary": qemu_binary.name,
                "qemu_binary_sha256": _sha256_file(qemu_binary),
                "qemu_package": item["qemu_package"],
                "qemu_package_version": item["qemu_package_version"],
                "machine_type": item["machine_type"],
                "cpu": item["cpu"],
            }
        )
    return environments


def snp_prediction(args: argparse.Namespace, *, contract=None, measure=None) -> dict:
    """The v5 prediction: one launch digest per active shape of the SEV-SNP platform document
    (``contract`` for tests; the committed document otherwise).
    """

    provenance = _provenance_module()
    measure = _snp_measure if measure is None else measure
    if contract is None:
        sys.path.insert(0, str(REPO / "host-tools" / "scripts"))
        try:
            from chutes.guest.gpu_tdx_profiles import (
                load_gpu_platform_profile_contract_for_tee,
            )
        finally:
            sys.path.remove(str(REPO / "host-tools" / "scripts"))
        contract = load_gpu_platform_profile_contract_for_tee("sev-snp")
    if args.processor_model not in provenance.SNP_GPU_PROCESSOR_MODELS:
        raise ValueError(
            "SEV-SNP GPU processor model must be one of "
            f"{sorted(provenance.SNP_GPU_PROCESSOR_MODELS)}"
        )
    launch_contract = provenance.validate_gpu_snp_launch_contract(
        json.loads(
            _regular(args.snp_launch_contract, "SNP launch contract").read_bytes()
        )
    )
    for path, field in (
        (args.kernel, "kernel_sha256"),
        (args.initrd, "initrd_sha256"),
        (args.cmdline, "cmdline_sha256"),
        (args.ovmf, "firmware_sha256"),
    ):
        if (
            _sha256_file(_regular(path, "SEV-SNP prediction input"))
            != launch_contract[field]
        ):
            raise ValueError(f"{path} differs from the SNP launch contract's {field}")
    roothash = (
        _regular(args.roothash, "verity root hash").read_text(encoding="ascii").strip()
    )
    append = args.cmdline.read_text(encoding="ascii").rstrip("\n")
    if f"verity.roothash={roothash}" not in append.split():
        raise ValueError(
            "the SNP platform cmdline does not bind the image's verity root hash"
        )
    if launch_contract["platform_tables"]["cmdline"] != append:
        raise ValueError(
            "the SNP launch contract's platform_tables name another command line"
        )
    active = [profile for profile in contract.profiles if profile.status == "active"]
    environments = _snp_launch_environments(
        args.launch_environments, active, launch_contract
    )
    measurements = []
    for profile in active:
        for shape in profile.shapes:
            measurements.append(
                {
                    "name": provenance.snp_gpu_measurement_name(
                        args.processor_model,
                        CURRENT_GPU_VERSION,
                        profile.profile_id,
                        shape.shape_id,
                    ),
                    "profile_id": profile.profile_id,
                    "shape_id": shape.shape_id,
                    "management_mode": "platform",
                    "values": {
                        "measurement": measure(
                            args,
                            vcpus=shape.vcpus,
                            vcpu_type=launch_contract["vcpu_type"],
                            append=append,
                        )
                    },
                }
            )
    return {
        "schema_version": 5,
        "tee_type": "sev-snp",
        "processor_model": args.processor_model,
        "platform_profile_contract_sha256": contract.digest_sha256,
        "launch_contract": launch_contract,
        "artifacts": {
            "boot_mode": "direct",
            "root_mode": "dm-verity",
            "image_sha256": _sha256_file(args.image),
            "kernel_sha256": launch_contract["kernel_sha256"],
            "initrd_sha256": launch_contract["initrd_sha256"],
            "cmdline_sha256": {"platform": launch_contract["cmdline_sha256"]},
            "verity_roothash": roothash,
            "kernel_measurement_mode": "snp-kernel-hashes",
        },
        "launch_environments": environments,
        "measurements": measurements,
        "hardware_evidence": [],
    }


def snp_predict_stage(args: argparse.Namespace) -> None:
    _require_managed_gpu_image(args.image)
    _regular(args.image, "SEV-SNP GPU image")
    provenance = _provenance_module()
    prediction = snp_prediction(args)
    args.output.write_bytes(_canonical_bytes(prediction))
    provenance.load_predicted_gpu_snp_measurements(
        args.output, version=CURRENT_GPU_VERSION
    )


def qualify_stage(args: argparse.Namespace) -> None:
    """Sign the static closure used only to stage target qualification."""

    _require_managed_gpu_image(args.image)
    for path in (
        args.image,
        args.prediction,
        args.source_manifest,
        args.signing_key,
    ):
        _regular(path, "static qualification input")
    source_digest = hashlib.sha256(args.source_manifest.read_bytes()).hexdigest()
    _run(
        [
            sys.executable,
            str(REPO / "guest-tools/scripts/guest-image-provenance.py"),
            "--role",
            "gpu",
            "--provider",
            "bare-metal",
            "--tee-type",
            "tdx" if _tee_type(args) == "tdx" else "sev-snp",
            "--debug-build",
            "false",
            "--debug-logging",
            "false",
            "--image",
            str(args.image.resolve()),
            "--predicted-gpu-measurements",
            str(args.prediction.resolve()),
            "--version",
            CURRENT_GPU_VERSION,
            "--source-manifest",
            str(args.source_manifest.resolve()),
            "--source-manifest-sha256",
            source_digest,
            "--static-qualification-target-profile",
            args.target_profile_id,
            "--output",
            str(args.output.resolve()),
            "--signature-output",
            str(args.signature_output.resolve()),
            "--signing-key",
            str(args.signing_key.resolve()),
        ]
    )
    for path in (args.output, args.signature_output):
        _regular(path, "signed static qualification output")
        Path(f"{path}.sha256").write_text(f"{_sha256_file(path)}\n", encoding="ascii")


def finalize_stage(args: argparse.Namespace) -> None:
    _require_managed_gpu_image(args.image)
    from reproduction_contract import (
        load_builder_keys,
        load_document,
        sha256_file,
        validate_reproduction,
        verify_signature,
    )

    reproduction = getattr(args, "reproduction", None)
    if reproduction is None:
        raise ValueError("finalization requires a signed matched reproduction record")
    if not args.reproduction_signature or not args.reproduction_public_key:
        raise ValueError("reproduction signature and trusted public key are required")
    builder_keys = getattr(args, "reproduction_builder_keys", None)
    if builder_keys is None:
        raise ValueError("finalization requires the builder-key registry")
    verify_signature(
        reproduction, args.reproduction_signature, args.reproduction_public_key
    )
    validate_reproduction(
        load_document(reproduction),
        builder_keys=load_builder_keys(builder_keys),
        comparison_public_key=args.reproduction_public_key,
        artifacts={
            "qcow2": sha256_file(args.image),
            "predicted_measurements": sha256_file(args.prediction),
        },
        source_manifest_sha256=sha256_file(args.source_manifest),
    )
    for path in (
        args.image,
        args.prediction,
        args.source_manifest,
        args.signing_key,
    ):
        _regular(path, "provenance finalization input")
    if not args.evidence_dir.is_dir():
        raise ValueError("provenance finalization refuses absent hardware evidence")
    source_digest = hashlib.sha256(args.source_manifest.read_bytes()).hexdigest()
    tee_type = _tee_type(args)
    _run(
        [
            sys.executable,
            str(REPO / "guest-tools/scripts/guest-image-provenance.py"),
            "--role",
            "gpu",
            "--provider",
            "bare-metal",
            "--tee-type",
            "tdx" if tee_type == "tdx" else "sev-snp",
            "--debug-build",
            "false",
            "--debug-logging",
            "false",
            "--image",
            str(args.image.resolve()),
            "--predicted-gpu-measurements",
            str(args.prediction.resolve()),
            "--version",
            CURRENT_GPU_VERSION,
            "--source-manifest",
            str(args.source_manifest.resolve()),
            "--source-manifest-sha256",
            source_digest,
            "--gpu-hardware-evidence-dir",
            str(args.evidence_dir.resolve()),
            "--output",
            str(args.output.resolve()),
            "--signature-output",
            str(args.signature_output.resolve()),
            "--reproduction",
            str(args.reproduction.resolve()),
            "--reproduction-signature",
            str(args.reproduction_signature.resolve()),
            "--reproduction-public-key",
            str(args.reproduction_public_key.resolve()),
            "--reproduction-builder-keys",
            str(builder_keys.resolve()),
            "--signing-key",
            str(args.signing_key.resolve()),
        ]
    )
    base = args.image.with_suffix("")
    miner_cmdline = Path(f"{base}.tdx-cmdline.miner")
    if miner_cmdline.exists():
        raise ValueError(f"platform-only GPU artifact must not carry {miner_cmdline}")
    platform_sidecar = (
        "snp-cmdline.platform" if tee_type == "sev-snp" else "tdx-cmdline.platform"
    )
    if tee_type == "sev-snp" and Path(f"{base}.tdx-cmdline.platform").exists():
        raise ValueError(
            "an SEV-SNP GPU artifact must not carry a TDX platform sidecar"
        )
    artifacts = (
        args.image,
        Path(f"{base}.vmlinuz"),
        Path(f"{base}.initrd"),
        Path(f"{base}.{platform_sidecar}"),
        args.output,
        args.signature_output,
    )
    for path in artifacts:
        _regular(path, "finalized artifact")
        Path(f"{path}.sha256").write_text(f"{_sha256_file(path)}\n", encoding="ascii")


def reproduce_stage(args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        str(REPO / "guest-tools/scripts/reproduction-record.py"),
        "compare",
    ]
    signatures = getattr(args, "record_signature", None) or []
    if len(signatures) != len(args.record):
        raise ValueError("every --record needs exactly one --record-signature")
    for record, signature in zip(args.record, signatures):
        command.extend(["--record", str(record), "--record-signature", str(signature)])
    command.extend(
        [
            "--builder-keys",
            str(args.builder_keys),
            "--output",
            str(args.output),
            "--signature-output",
            str(args.signature_output),
            "--signing-key",
            str(args.signing_key),
        ]
    )
    _run(command)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    source = sub.add_parser("source")
    source.add_argument("--launch-public-key", type=Path, required=True)
    source.add_argument("--launch-key-epoch", type=int, required=True)
    source.add_argument("--output", type=Path, required=True)
    source.add_argument("--tee-type", choices=("tdx", "sev-snp"), default="tdx")
    source.set_defaults(handler=source_stage)

    build = sub.add_parser("build")
    build.add_argument("--validator-ca", type=Path, required=True)
    build.add_argument("--launch-public-key", type=Path, required=True)
    build.add_argument("--launch-key-epoch", type=int, required=True)
    build.add_argument("--cosign-public-key", type=Path, required=True)
    build.add_argument("--build-inputs", type=Path, required=True)
    build.add_argument("--source-manifest", type=Path, required=True)
    build.add_argument(
        "--owner-vm",
        action="store_true",
        help="Build a nondebug owner VM; continue with chutes vm, not managed GPU release stages.",
    )
    build.add_argument(
        "--application-dir",
        type=Path,
        help="Explicit application directory imported into /opt/application (--owner-vm only).",
    )
    build.add_argument(
        "--application-entrypoint",
        help="Immutable executable below /opt/application (--owner-vm only).",
    )
    build.add_argument(
        "--extra-vars-file",
        dest="extra_vars_files",
        type=Path,
        action="append",
        default=[],
        help=(
            "Ansible extra-vars overlay passed as `-e @FILE` after the pipeline "
            "variables (repeatable). Dev posture only, e.g. a development "
            "identity overlay kept outside the checkout; a publishable build "
            "passes none. Overlays are bound into the checkpoint binding."
        ),
    )
    build.add_argument(
        "--kernel-bzimage",
        type=Path,
        help=(
            "Managed builds: the class kernel lock's reproduced bzImage "
            "(guest_kernel_bzimage_src); refused with --owner-vm."
        ),
    )
    build.add_argument(
        "--python-archive",
        type=Path,
        help="The CPython 3.13 archive of the guest runtime (guest_python_archive_src).",
    )
    build.add_argument(
        "--nvevidence-python-archive",
        type=Path,
        help=(
            "The CPython 3.12 archive of the NVIDIA evidence runtime "
            "(nvevidence_python_archive_src)."
        ),
    )
    build.add_argument("--tee-type", choices=("tdx", "sev-snp"), default="tdx")
    build.add_argument(
        "--dev-build-checkpoint",
        action="store_true",
        help=(
            "Development only: resume from gpu-tee-vm.yml's keyed checkpoint "
            "(-e build_checkpoint=dev); needs --dev-record-key; refused for owner and SEV-SNP builds."
        ),
    )
    build.add_argument(
        "--dev-record-key",
        type=Path,
        help=(
            "Development only: the dev provenance key that signs a checkpoint hit's dev build record "
            "(-e provenance_cosign_key_src); its password only as COSIGN_PASSWORD in the environment."
        ),
    )
    build.set_defaults(handler=build_stage)

    predict = sub.add_parser("predict")
    for name in (
        "image",
        "kernel",
        "initrd",
        "roothash",
        "rtmr3-platform",
        "tdx-measure",
        "launch-environments",
        "output",
    ):
        predict.add_argument(f"--{name}", type=Path, required=True)
    predict.add_argument("--metadata-dir", type=Path, required=True)
    predict.set_defaults(handler=predict_stage)

    snp_predict = sub.add_parser(
        "snp-predict",
        help="SEV-SNP GPU v5 prediction (one launch digest per active shape)",
    )
    for name in (
        "image",
        "kernel",
        "initrd",
        "cmdline",
        "roothash",
        "ovmf",
        "snp-launch-contract",
        "snp-measure-tool-lock",
        "launch-environments",
        "output",
    ):
        snp_predict.add_argument(f"--{name}", type=Path, required=True)
    snp_predict.add_argument("--snp-measure-tool", default="sev-snp-measure")
    snp_predict.add_argument("--processor-model", required=True)
    snp_predict.set_defaults(handler=snp_predict_stage)

    evidence = sub.add_parser("evidence")
    evidence.add_argument("--prediction", type=Path, required=True)
    evidence.add_argument("--evidence-dir", type=Path, required=True)
    evidence.add_argument("--tee-type", choices=("tdx", "sev-snp"), default="tdx")
    evidence.set_defaults(handler=evidence_stage)

    capture = sub.add_parser("capture")
    capture.add_argument("--prediction", type=Path, required=True)
    capture.add_argument("--measurement-name", required=True)
    capture.add_argument("--cert", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--tee-type", choices=("tdx", "sev-snp"), default="tdx")
    capture.set_defaults(handler=capture_stage)

    qualify = sub.add_parser("qualify")
    qualify.add_argument("--image", type=Path, required=True)
    qualify.add_argument("--prediction", type=Path, required=True)
    qualify.add_argument("--source-manifest", type=Path, required=True)
    qualify.add_argument("--target-profile-id", required=True)
    qualify.add_argument("--signing-key", type=Path, required=True)
    qualify.add_argument("--output", type=Path, required=True)
    qualify.add_argument("--signature-output", type=Path, required=True)
    qualify.add_argument("--tee-type", choices=("tdx", "sev-snp"), default="tdx")
    qualify.set_defaults(handler=qualify_stage)

    finalize = sub.add_parser("finalize")
    finalize.add_argument("--image", type=Path, required=True)
    finalize.add_argument("--prediction", type=Path, required=True)
    finalize.add_argument("--source-manifest", type=Path, required=True)
    finalize.add_argument("--evidence-dir", type=Path, required=True)
    finalize.add_argument("--signing-key", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.add_argument("--signature-output", type=Path, required=True)
    finalize.add_argument("--reproduction", type=Path, required=True)
    finalize.add_argument("--reproduction-signature", type=Path, required=True)
    finalize.add_argument("--reproduction-public-key", type=Path, required=True)
    finalize.add_argument("--reproduction-builder-keys", type=Path, required=True)
    finalize.add_argument("--tee-type", choices=("tdx", "sev-snp"), default="tdx")
    finalize.set_defaults(handler=finalize_stage)

    reproduce = sub.add_parser("reproduce")
    reproduce.add_argument("--record", type=Path, action="append", required=True)
    reproduce.add_argument(
        "--record-signature", type=Path, action="append", required=True
    )
    reproduce.add_argument("--builder-keys", type=Path, required=True)
    reproduce.add_argument("--output", type=Path, required=True)
    reproduce.add_argument("--signature-output", type=Path, required=True)
    reproduce.add_argument("--signing-key", type=Path, required=True)
    reproduce.set_defaults(handler=reproduce_stage)
    args = parser.parse_args()
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
