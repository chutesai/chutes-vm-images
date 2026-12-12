#!/usr/bin/env python3
"""Predict a GCP image's measured boot at build time.

Each builder runs this on its own sealed disk, never a booted VM; the prediction is the build record's
``predicted_measurements`` artifact and the only source of GCP provenance values. The image is created
with its sealed root's signed ``dbx`` update as its ``dbx`` initial state, so every boot measures that
payload.

``inputs`` writes the sealed disk's digest manifest (``chutes.gcp-prediction-inputs.v1``). ``predict``
writes ``chutes.gcp-measurement-prediction.v1``: per TDX row RTMR1-3, the RTMR0 template and its value
at the reference CFV (plus ACPI-variant alternatives); per SEV-SNP row PCR4/7/8/9 and the PCR0 rule.
A production posture refuses provisional profiles. Offline: nothing is fetched; the firmware index's
reference values are taken as given (the Chutes validator verifies Google's signed endorsements and
applies the same rules).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

import gcp_prediction as model

SCRIPTS = Path(__file__).resolve().parent
DEFAULT_PROFILES_ROOT = SCRIPTS.parent / "gcp-platform-profiles"
INDEX_SCHEMA = "chutes.gce-firmware-index.v1"
BUILD_IDENTITY_SCHEMA = "chutes.cpu-build-identity"
INPUTS_KEYS = frozenset({"schema", "gpt", "esp", "boot", "dbx_update_sha256"})
# The most RTMR0 alternatives one TDX row may carry beside its own template.
MAX_RTMR0_ALTERNATIVES = 8
DBX_UPDATE_PATH = "usr/share/secureboot/updates/dbx/dbxupdate_x64.bin"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX96 = re.compile(r"[0-9a-f]{96}")
_ROW_RE = re.compile(r"([0-9]+)(?:=([a-z0-9][a-z0-9-]{0,62})(?::([a-z0-9]+))?)?")
MAX_INPUT_FILE_BYTES = 512 * 1024 * 1024
GPT_PREFIX_BYTES = 34 * 512


def _fail(message: str) -> None:
    raise model.PredictionError(message)


def _profile_tool():
    name = "_gcp_platform_profile"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / "gcp-platform-profile.py"
    )
    if spec is None or spec.loader is None:
        _fail("gcp-platform-profile.py is missing beside the predictor")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def canonical_bytes(document: Mapping[str, Any]) -> bytes:
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(path: Path, what: str) -> bytes:
    try:
        if path.stat().st_size > MAX_INPUT_FILE_BYTES:
            _fail(f"{what} exceeds the size bound")
        return path.read_bytes()
    except OSError as exc:
        raise model.PredictionError(f"{what} is missing or unreadable: {path}") from exc


def _read_gpt_prefix(path: Path) -> bytes:
    """LBA 0-33 of the sealed disk: the raw disk itself (of any size) or its extracted prefix.

    Only these 34 sectors are read, so the per-input size bound does not apply to the disk.
    """
    try:
        with path.open("rb") as handle:
            prefix = handle.read(GPT_PREFIX_BYTES)
    except OSError as exc:
        raise model.PredictionError(
            f"the sealed disk is missing or unreadable: {path}"
        ) from exc
    if len(prefix) < GPT_PREFIX_BYTES:
        _fail("the sealed disk is shorter than its GPT (LBA 0-33)")
    return prefix


def _esp_file(esp: Path, relative: str) -> Path:
    """A path on the ESP, looked up case-insensitively (FAT)."""
    current = esp
    for component in relative.split("/"):
        if not current.is_dir():
            _fail(f"ESP file {relative} is missing")
        matches = [
            child
            for child in current.iterdir()
            if child.name.lower() == component.lower()
        ]
        if len(matches) != 1:
            _fail(f"ESP file {relative} is missing or ambiguous")
        current = matches[0]
    if not current.is_file():
        _fail(f"ESP file {relative} is not a file")
    return current


def _boot_pair(boot: Path, release: str) -> None:
    """The sealed /boot carries exactly one versioned kernel/initrd pair and no grubenv."""
    versioned = sorted(
        path.name
        for path in boot.iterdir()
        if re.fullmatch(r"(vmlinuz|initrd\.img)-.+", path.name)
    )
    if versioned != [f"initrd.img-{release}", f"vmlinuz-{release}"]:
        _fail(
            f"the sealed /boot must carry exactly the {release} kernel/initrd pair: {versioned}"
        )
    if (boot / "grub" / "grubenv").exists():
        _fail("the sealed /boot carries a GRUB environment file (grubenv)")


def build_inputs(
    *,
    sectors: bytes,
    esp: Path,
    boot: Path,
    dbx_update: bytes,
    kernel_release: str,
    require_static: bool = True,
) -> dict[str, Any]:
    """The ``chutes.gcp-prediction-inputs.v1`` digest manifest of a sealed GCP disk.

    ``require_static`` is relaxed only by the test-fixture producer, whose recorded images carry a
    stock ``grub.cfg``; it reproduces their non-GRUB registers.
    """
    partitions = model.gpt_partitions(sectors)
    esps = [
        item for item in partitions if item["type"] == str(model.EFI_SYSTEM_PARTITION)
    ]
    boots = [
        item for item in partitions if item["type"] == str(model.XBOOTLDR_PARTITION)
    ]
    if len(esps) != 1 or len(boots) != 1:
        _fail(
            "the GPT must carry exactly one EFI system and one XBOOTLDR (/boot) partition"
        )
    shim = _read(_esp_file(esp, "EFI/ubuntu/shimx64.efi"), "shimx64.efi")
    grub = _read(_esp_file(esp, "EFI/ubuntu/grubx64.efi"), "grubx64.efi")
    stub = _read(_esp_file(esp, "EFI/ubuntu/grub.cfg"), "the ESP grub.cfg")
    model.esp_stub_boot_uuid(stub)
    csv = _read(_esp_file(esp, "EFI/ubuntu/BOOTX64.CSV"), "BOOTX64.CSV")
    if require_static:
        _boot_pair(boot, kernel_release)
    kernel = _read(boot / f"vmlinuz-{kernel_release}", "the kernel")
    initrd = _read(boot / f"initrd.img-{kernel_release}", "the initrd")
    grub_cfg = _read(boot / "grub" / "grub.cfg", "the /boot grub.cfg")
    cmdline = (
        model.static_grub_cmdline(grub_cfg, kernel_release) if require_static else None
    )
    lst = {
        name: model.digests_of(
            _read(boot / "grub" / "x86_64-efi" / f"{name}.lst", f"{name}.lst")
        )
        for name in model.LST_FILES
    }
    model.authenticated_update_payload(dbx_update)
    esp_partition = esps[0]
    return {
        "schema": model.INPUTS_SCHEMA,
        "gpt": {
            "event_data": model.gpt_event_data(sectors).hex(),
            "esp_partition": {
                key: esp_partition[key]
                for key in ("number", "guid", "first_lba", "size_lba")
            },
            "boot_partition": boots[0]["number"],
        },
        "esp": {
            "shim": {
                "authenticode": {
                    name: model.authenticode_hash(shim, name).hex()
                    for name in model.ALGORITHMS
                },
                "vendor_cert": model.shim_vendor_cert(shim).hex(),
                "sbat_levels": {
                    name: value.hex()
                    for name, value in model.shim_sbat_levels(shim).items()
                },
                "signer_issuer": authenticode_signer_issuer(shim).hex(),
            },
            "grub": {
                "authenticode": {
                    name: model.authenticode_hash(grub, name).hex()
                    for name in model.ALGORITHMS
                }
            },
            "bootx64_csv": csv.hex(),
            "grub_cfg": {"bytes": stub.hex(), "digests": model.digests_of(stub)},
        },
        "boot": {
            "kernel_release": kernel_release,
            "kernel_cmdline": cmdline,
            "grub_cfg": {
                "bytes": grub_cfg.hex(),
                "digests": model.digests_of(grub_cfg),
            },
            "kernel": {
                "file": model.digests_of(kernel),
                "authenticode": {
                    name: model.authenticode_hash(kernel, name).hex()
                    for name in model.ALGORITHMS
                },
            },
            "initrd": {"file": model.digests_of(initrd)},
            "lst": lst,
        },
        "dbx_update_sha256": sha256_hex(dbx_update),
    }


def authenticode_signer_issuer(pe: bytes) -> bytes:
    """The issuer ``Name`` (raw DER) of a signed PE image's Authenticode signer (the
    ``IssuerAndSerialNumber`` of its first ``SignerInfo``); the db authority under Secure Boot is the
    db certificate whose subject this is."""
    _coff, _sections, _optional_size, optional, magic = model._pe_offsets(pe)
    directories = optional + (112 if magic == 0x20B else 96)
    offset, size = struct.unpack_from("<II", pe, directories + 8 * 4)
    if not offset or size < 8 or offset + size > len(pe):
        _fail("the PE image carries no Authenticode signature")
    certificate = pe[offset + 8 : offset + size]
    content_tag, content_start, content_end = model._der_element(certificate, 0)
    children = model._der_children(certificate, content_start, content_end)
    if content_tag != 0x30 or len(children) < 2 or children[1][0] != 0xA0:
        _fail("the Authenticode signature is not a PKCS#7 ContentInfo")
    _tag, explicit_start, explicit_end = model._der_element(certificate, children[1][1])
    signed_tag, signed_start, signed_end = model._der_element(
        certificate, explicit_start
    )
    signed = model._der_children(certificate, signed_start, signed_end)
    signer_sets = [item for item in signed if item[0] == 0x31]
    if signed_tag != 0x30 or len(signer_sets) < 2:
        _fail("the Authenticode SignedData carries no SignerInfos")
    _tag, infos_start, infos_end = model._der_element(certificate, signer_sets[-1][1])
    infos = model._der_children(certificate, infos_start, infos_end)
    if not infos:
        _fail("the Authenticode SignedData carries no SignerInfo")
    _tag, info_start, info_end = model._der_element(certificate, infos[0][1])
    fields = model._der_children(certificate, info_start, info_end)
    if len(fields) < 2 or fields[1][0] != 0x30:
        _fail(
            "the Authenticode SignerInfo does not name its signer by issuer and serial"
        )
    _tag, sid_start, sid_end = model._der_element(certificate, fields[1][1])
    issuer = model._der_children(certificate, sid_start, sid_end)[0]
    return certificate[issuer[1] : issuer[2]]


def validate_inputs(
    document: Mapping[str, Any], *, require_static: bool = True
) -> dict[str, Any]:
    if not isinstance(document, dict) or set(document) != INPUTS_KEYS:
        _fail(f"the inputs manifest must carry exactly {sorted(INPUTS_KEYS)}")
    if document["schema"] != model.INPUTS_SCHEMA:
        _fail(f"not a {model.INPUTS_SCHEMA} manifest")
    if not isinstance(document["dbx_update_sha256"], str) or not _HEX64.fullmatch(
        document["dbx_update_sha256"]
    ):
        _fail("dbx_update_sha256 must be 64 lower-case hex")
    boot = document["boot"]
    release = boot.get("kernel_release")
    if require_static:
        cmdline = model.static_grub_cmdline(
            bytes.fromhex(boot["grub_cfg"]["bytes"]), release
        )
        if boot.get("kernel_cmdline") != cmdline:
            _fail("the manifest's kernel_cmdline is not its static grub.cfg's")
        model.esp_stub_boot_uuid(bytes.fromhex(document["esp"]["grub_cfg"]["bytes"]))
    return dict(document)


# --- the firmware index, the posture, the profiles ---------------------------------------------------


def load_index(data: bytes) -> dict[str, Any]:
    try:
        index = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise model.PredictionError(f"the firmware index is not JSON: {exc}") from exc
    if not isinstance(index, dict) or index.get("schema") != INDEX_SCHEMA:
        _fail(f"not a {INDEX_SCHEMA} document")
    if canonical_bytes(index) != data:
        _fail(
            "the firmware index is not in its canonical JSON form (sorted keys, no whitespace)"
        )
    if not isinstance(index.get("builds"), list) or not index["builds"]:
        _fail("the firmware index lists no build")
    return index


def reference_build(
    index: Mapping[str, Any], uefi_sha384: Optional[str]
) -> dict[str, Any]:
    builds = index["builds"]
    if uefi_sha384 is None:
        if len(builds) != 1:
            _fail("the firmware index lists several builds: name the reference build")
        return dict(builds[0])
    matches = [
        build for build in builds if build.get("uefi_sha384") == uefi_sha384.lower()
    ]
    if len(matches) != 1:
        _fail(f"the firmware index does not list reference build {uefi_sha384}")
    return dict(matches[0])


def development_posture(identity: bytes, debug_build: bool) -> dict[str, Any]:
    """The build's posture: development when ``debug_build`` or the sidecar's ``dev_identity``
    (the dev-identity rule, re-derived as ``reproduction_contract`` does)."""
    try:
        sidecar = json.loads(identity)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise model.PredictionError(
            f"the build-identity sidecar is not JSON: {exc}"
        ) from exc
    if (
        not isinstance(sidecar, dict)
        or sidecar.get("schema") != BUILD_IDENTITY_SCHEMA
        or sidecar.get("version") != 1
        or not isinstance(sidecar.get("dev_identity"), bool)
    ):
        _fail(f"not a {BUILD_IDENTITY_SCHEMA} v1 sidecar with a boolean dev_identity")
    development = bool(debug_build) or sidecar["dev_identity"]
    return {
        "debug_build": bool(debug_build),
        "dev_identity": sidecar["dev_identity"],
        "posture": "development" if development else "production",
    }


def _qualification(root: Path, subject: str, posture: Mapping[str, Any]) -> str:
    status = _profile_tool().qualification(root, subject)
    if status["status"] != "stock-qualified" and posture["posture"] == "production":
        _fail(
            f"production posture refuses {subject}: {status['status']} "
            f"({'; '.join(status['reasons'])})"
        )
    return status["status"]


def normalize_rows(
    rows: list[tuple[Any, ...]],
) -> list[tuple[int, Optional[str], Optional[str]]]:
    """``(vcpus, machine_type[, topology])`` rows, unique on (vcpus, topology), in the
    prediction's order: the boot-disk-only rows by vCPUs, then each topology's rows by vCPUs.
    """
    normalized: list[tuple[int, Optional[str], Optional[str]]] = []
    for row in rows:
        if len(row) not in (2, 3):
            _fail("a row is (vcpus, machine_type[, topology])")
        vcpus, machine_type = row[0], row[1]
        topology = row[2] if len(row) == 3 else None
        if topology is not None and topology not in model.TOPOLOGIES:
            _fail(f"unknown disk topology {topology!r} (known: {model.TOPOLOGIES})")
        normalized.append((vcpus, machine_type, topology))
    keys = [(vcpus, topology) for vcpus, _machine_type, topology in normalized]
    if not normalized or len(set(keys)) != len(keys):
        _fail(
            "each provenance row (vCPU class and disk topology) is named exactly once"
        )
    return sorted(
        normalized, key=lambda row: (row[2] is not None, row[2] or "", row[0])
    )


def data_volume_profiles(
    tool, root: Path, machine_type: str, topology: str, posture: Mapping[str, Any]
) -> list[str]:
    """The profiles a data-volume row (pd2 and beyond) is predicted over: the machine type's
    ACPI-variant profiles of that topology, in variant order. No base profile exists for these
    layouts, so the first is the row's template and each other one an RTMR0 alternative (an ACPI
    host variant of the same layout); a host generation without a profile fails closed with a
    volume. A production posture admits only stock-qualified profiles; a size without one fails
    the build.
    """
    found = tool.acpi_variant_ids(root, machine_type, topology)
    production = posture["posture"] == "production"
    if production:
        found = [
            profile_id
            for profile_id in found
            if tool.qualification(root, profile_id)["status"] == "stock-qualified"
        ]
    if not found:
        _fail(
            f"a {topology} row of {machine_type} is predicted over at least one "
            f"{'stock-qualified ' if production else ''}ACPI-variant profile (found none)"
        )
    return found


def require_distinct_templates(rows: list[dict[str, Any]]) -> None:
    """Every RTMR0 template of one machine type is distinct, across all its rows (every disk count) and
    their alternatives: a measured RTMR0 then selects one layout, and so one count, at most.
    """
    seen: dict[tuple, str] = {}
    for row in rows:
        templates = [row["rtmr0_template"]] + [
            alternative["rtmr0_template"]
            for alternative in row.get("rtmr0_alternatives", [])
        ]
        for template in templates:
            key = (
                row["machine_type"],
                template["before_cfv"],
                tuple(template["after_cfv"]),
            )
            if key in seen:
                _fail(
                    f"RTMR0 templates {seen[key]} and {template['profile_id']} of "
                    f"{row['machine_type']} are the same measurement"
                )
            seen[key] = template["profile_id"]


def predictor_sources() -> dict[str, str]:
    names = (
        "gcp_prediction.py",
        "gcp-predict-measurements.py",
        "gcp-platform-profile.py",
    )
    return {name: sha256_hex((SCRIPTS / name).read_bytes()) for name in names}


def predict(
    *,
    inputs: Mapping[str, Any],
    tee_type: str,
    secure_boot: bool,
    dbx_update: bytes,
    index_bytes: bytes,
    reference_uefi: Optional[str],
    posture: Mapping[str, Any],
    era: str,
    rows: list[tuple[Any, ...]],
    rtmr3: Optional[str],
    profiles_root: Path = DEFAULT_PROFILES_ROOT,
    boot_order_variants: bool = False,
) -> dict[str, Any]:
    """The ``chutes.gcp-measurement-prediction.v1`` document of one GCP image. Every boot measures
    the payload of ``dbx_update`` (the image's ``dbx`` initial state, its sha256 the manifest's
    ``dbx_update_sha256``), so PCR7 and RTMR0 are predicted from it; PK, KEK and db are the era's."""
    validate_inputs(inputs)
    if tee_type not in ("tdx", "sev-snp"):
        _fail("tee_type must be tdx or sev-snp")
    if sha256_hex(dbx_update) != inputs["dbx_update_sha256"]:
        _fail(
            "the dbx update is not the sealed root's (the inputs manifest's dbx_update_sha256)"
        )
    dbx = model.authenticated_update_payload(dbx_update)
    tool = _profile_tool()
    era_doc = tool.load_era(profiles_root, era)
    era_values = tool.era_values(era_doc)
    index = load_index(index_bytes)
    reference = reference_build(index, reference_uefi)
    ordered = normalize_rows(rows)
    qualification: dict[str, Any] = {"era": _qualification(profiles_root, era, posture)}
    profiles: dict[str, str] = {}
    prediction_rows: list[dict[str, Any]] = []
    events: dict[str, list[dict[str, Any]]] = {}
    if tee_type == "tdx":
        if not isinstance(reference.get("tdx"), dict) or not reference.get(
            "cfv_sha384"
        ):
            _fail(
                "the reference build carries no TDX entry with a configuration volume"
            )
        if rtmr3 is None or not _HEX96.fullmatch(rtmr3.lower()):
            _fail("a TDX prediction needs the build's predicted RTMR3 (96 hex)")
        rtmr1_events = model.tdx_rtmr1_events(inputs, secure_boot=secure_boot)
        rtmr2_events = model.tdx_rtmr2_events(inputs)
        rtmr1 = model.replay_events(rtmr1_events, "sha384")
        rtmr2 = model.replay_events(rtmr2_events, "sha384")
        qualification["profiles"] = {}
        profile_ids = set(tool.profile_ids(profiles_root))
        for vcpus, machine_type, topology in ordered:
            if not machine_type:
                _fail(f"TDX row {vcpus} names no machine type (VCPUS=MACHINE_TYPE)")
            # pd2 and beyond: over the size's ACPI-variant profiles of the layout, the first one the
            # template and the others its ACPI alternatives (data_volume_profiles); otherwise over
            # the base profile, with its ACPI variants as alternatives.
            variant_only = model.data_disks(topology) > 1
            if variant_only:
                profile_id, *variant_ids = data_volume_profiles(
                    tool, profiles_root, machine_type, topology, posture
                )
            else:
                profile_id = tool.profile_id_for(machine_type, topology)
                variant_ids = tool.acpi_variant_ids(
                    profiles_root, machine_type, topology
                )
            profile = tool.load_profile(profiles_root, profile_id)
            if profile.get("topology") != topology:
                _fail(
                    f"profile {profile_id} is not the {topology or 'boot-disk-only'} topology"
                )
            if profile["uefi_defaults_era"] != era:
                _fail(
                    f"profile {profile_id} names era {profile['uefi_defaults_era']}, not {era}"
                )
            profile_sha256 = tool.document_sha256(profile)
            profiles[profile_id] = profile_sha256
            qualification["profiles"][profile_id] = _qualification(
                profiles_root, profile_id, posture
            )
            template, _rtmr0_events = model.rtmr0_template(
                inputs,
                profile,
                era_values,
                dbx,
                profile_sha256=profile_sha256,
                secure_boot=secure_boot,
            )
            tdx_row: dict[str, Any] = {
                "vcpus": vcpus,
                "machine_type": machine_type,
                "rtmr0_template": template,
                "rtmr0_reference": model.evaluate_rtmr0_template(
                    template, reference["cfv_sha384"]
                ),
                "rtmr1": rtmr1,
                "rtmr2": rtmr2,
                "rtmr3": rtmr3.upper(),
            }
            if topology is not None:
                tdx_row["topology"] = topology
            alternatives = []
            # A boot-order variant exists only of an ACPI-variant profile: a pd2 row's template and
            # its admitted ACPI alternatives, or a pd1 row's admitted ACPI alternatives, never a base
            # profile.
            sources = [profile] if tool.ACPI_VARIANT_KEY in profile else []

            def admit(alternative_id: str, alternative: dict[str, Any]) -> bool:
                """A production posture predicts only stock-qualified alternatives (a provisional one
                is left out, so its hosts or layouts fail closed); a development posture records
                provisional ones."""
                status = tool.qualification(profiles_root, alternative_id)["status"]
                if status != "stock-qualified" and posture["posture"] == "production":
                    return False
                alternative_sha256 = tool.document_sha256(alternative)
                profiles[alternative_id] = alternative_sha256
                qualification["profiles"][alternative_id] = status
                alternative_template, _events = model.rtmr0_template(
                    inputs,
                    alternative,
                    era_values,
                    dbx,
                    profile_sha256=alternative_sha256,
                    secure_boot=secure_boot,
                )
                alternatives.append(
                    {
                        "rtmr0_template": alternative_template,
                        "rtmr0_reference": model.evaluate_rtmr0_template(
                            alternative_template, reference["cfv_sha384"]
                        ),
                    }
                )
                return True

            # ACPI host variants: the same platform with another host generation's ACPI tables (of a
            # data-volume row: the layout's ACPI variants other than its template).
            for variant_id in variant_ids:
                variant = tool.load_profile(profiles_root, variant_id)
                if variant_only:
                    tool.check_acpi_sibling(profile, variant)
                else:
                    tool.check_acpi_variant(profile, variant)
                if admit(variant_id, variant):
                    sources.append(variant)
            # Boot-order variants (owner VM stage 0 only), each from its own profile, which must equal
            # its source's but for BootOrder.
            for layout in (
                model.BOOT_ORDER_VARIANTS.get(topology, ())
                if boot_order_variants
                else ()
            ):
                base_variant_id = tool.profile_id_for(machine_type, layout)
                if base_variant_id in profile_ids:
                    _fail(
                        f"profile {base_variant_id} is a {layout} boot-order variant of a base "
                        "profile: a boot-order variant is admitted only of an ACPI-variant "
                        "profile in the same row; "
                        f"commit it as tdx-{machine_type}-acpi<n>-{layout} or remove it"
                    )
                for source in sources:
                    layout_id = tool.profile_id_for(
                        machine_type, layout, source.get(tool.ACPI_VARIANT_KEY)
                    )
                    if layout_id not in profile_ids:
                        continue
                    layout_profile = tool.load_profile(profiles_root, layout_id)
                    tool.check_boot_order_variant(source, layout_profile)
                    admit(layout_id, layout_profile)
            if len(alternatives) > MAX_RTMR0_ALTERNATIVES:
                _fail(
                    f"profile {profile_id} has more than {MAX_RTMR0_ALTERNATIVES} RTMR0 alternatives"
                )
            if alternatives:
                tdx_row["rtmr0_alternatives"] = alternatives
            prediction_rows.append(tdx_row)
        require_distinct_templates(prediction_rows)
        events = {
            "RTMR1": [event.entry("sha384") for event in rtmr1_events],
            "RTMR2": [event.entry("sha384") for event in rtmr2_events],
        }
        reference_record = {
            key: reference[key]
            for key in ("uefi_sha384", "endorsement_sha256", "cfv_sha384")
        }
        reference_record["svn"] = reference["tdx"]["svn"]
    else:
        snp = reference.get("snp")
        if not isinstance(snp, dict):
            _fail("the reference build carries no SEV-SNP entry")
        pcr4 = model.vtpm_pcr4_events(inputs, secure_boot=secure_boot)
        pcr7 = model.vtpm_pcr7_events(inputs, era_values, dbx, secure_boot=secure_boot)
        pcr8, pcr9 = model.vtpm_grub_events(inputs)
        pcr0 = model.gce_pcr0_events(snp["svn"], "sev-snp")
        vtpm_pcrs = {
            "4": model.replay_events(pcr4, "sha256"),
            "7": model.replay_events(pcr7, "sha256"),
            "8": model.replay_events(pcr8, "sha256"),
            "9": model.replay_events(pcr9, "sha256"),
        }
        for vcpus, machine_type, topology in ordered:
            if topology is not None:
                _fail(
                    f"SEV-SNP row {vcpus}: a disk topology is TDX-only (SEV-SNP measures its "
                    "boot options into unpinned PCR1)"
                )
            if vcpus < 2 or str(vcpus) not in snp.get("measurements", {}):
                _fail(
                    f"SEV-SNP row {vcpus}: the reference build endorses no measurement for "
                    "that vCPU count (key 1 is Google's SVSM selector, never a row)"
                )
            row: dict[str, Any] = {
                "vcpus": vcpus,
                "vtpm_pcrs": dict(vtpm_pcrs),
                "pcr0": {
                    "rule": model.PCR0_RULE,
                    "technology": "sev-snp",
                    "reference_svn": snp["svn"],
                    "reference_value": model.replay_events(pcr0, "sha256"),
                },
            }
            if machine_type:
                row["machine_type"] = machine_type
            prediction_rows.append(row)
        events = {
            "PCR0": [event.entry("sha256") for event in pcr0],
            "PCR4": [event.entry("sha256") for event in pcr4],
            "PCR7": [event.entry("sha256") for event in pcr7],
            "PCR8": [event.entry("sha256") for event in pcr8],
            "PCR9": [event.entry("sha256") for event in pcr9],
        }
        reference_record = {
            key: reference[key] for key in ("uefi_sha384", "endorsement_sha256")
        }
        reference_record["svn"] = snp["svn"]
    boot = inputs["boot"]
    return {
        "schema": model.PREDICTION_SCHEMA,
        "tee_type": tee_type,
        "secure_boot": secure_boot,
        "posture": dict(posture),
        "qualification": qualification,
        "image": {
            "kernel_release": boot["kernel_release"],
            "kernel_cmdline": boot["kernel_cmdline"],
            "grub_cfg_sha256": boot["grub_cfg"]["digests"]["sha256"],
            "kernel_sha256": boot["kernel"]["file"]["sha256"],
            "initrd_sha256": boot["initrd"]["file"]["sha256"],
            "shim_authenticode_sha256": inputs["esp"]["shim"]["authenticode"]["sha256"],
            "grub_authenticode_sha256": inputs["esp"]["grub"]["authenticode"]["sha256"],
        },
        "inputs": {
            "inputs_sha256": sha256_hex(canonical_bytes(inputs)),
            # The image's dbx initial state and its payload, the dbx every boot measures.
            "dbx_update_sha256": inputs["dbx_update_sha256"],
            "dbx_payload_sha256": sha256_hex(dbx),
            "firmware_index_sha256": sha256_hex(index_bytes),
            "era": {"id": era, "era_sha256": tool.document_sha256(era_doc)},
            "profiles": profiles,
            "predictor": predictor_sources(),
        },
        "reference_build": reference_record,
        "rows": prediction_rows,
        "events": events,
    }


# --- CLI -------------------------------------------------------------------------------------------


def _bool(value: str) -> bool:
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value == "true"


def _row(value: str) -> tuple[int, Optional[str], Optional[str]]:
    match = _ROW_RE.fullmatch(value)
    if match is None or (
        match.group(3) is not None and match.group(3) not in model.TOPOLOGIES
    ):
        raise argparse.ArgumentTypeError(
            "expected VCPUS, VCPUS=MACHINE_TYPE or VCPUS=MACHINE_TYPE:TOPOLOGY "
            f"(TOPOLOGY one of {', '.join(model.TOPOLOGIES)})"
        )
    return int(match.group(1)), match.group(2), match.group(3)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GCP build-time measurement prediction."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    inputs = commands.add_parser(
        "inputs", help="the digest manifest of a sealed GCP disk"
    )
    inputs.add_argument(
        "--disk",
        type=Path,
        required=True,
        help="the sealed raw disk or its LBA 0-33 prefix (only LBA 0-33 is read)",
    )
    inputs.add_argument(
        "--esp", type=Path, required=True, help="the ESP, mounted read-only"
    )
    inputs.add_argument(
        "--boot", type=Path, required=True, help="the sealed /boot, read-only"
    )
    inputs.add_argument(
        "--dbx-update", type=Path, required=True, help=f"the root's {DBX_UPDATE_PATH}"
    )
    inputs.add_argument("--kernel-release", required=True)
    inputs.add_argument("--out", type=Path, required=True)
    prediction = commands.add_parser(
        "predict", help="the chutes.gcp-measurement-prediction.v1"
    )
    prediction.add_argument("--inputs", type=Path, required=True)
    prediction.add_argument("--tee-type", choices=("tdx", "sev-snp"), required=True)
    prediction.add_argument(
        "--secure-boot",
        choices=("on", "off"),
        help="the class posture (default: TDX off, SEV-SNP on)",
    )
    prediction.add_argument(
        "--dbx-update",
        type=Path,
        required=True,
        help=f"the root's {DBX_UPDATE_PATH}: the image's dbx initial state (its sha256 the "
        "manifest's dbx_update_sha256)",
    )
    prediction.add_argument("--firmware-index", type=Path, required=True)
    prediction.add_argument(
        "--reference-build", help="the reference build's uefi_sha384"
    )
    prediction.add_argument("--build-identity", type=Path, required=True)
    prediction.add_argument("--debug-build", type=_bool, required=True)
    prediction.add_argument("--era", required=True)
    prediction.add_argument("--profiles-root", type=Path, default=DEFAULT_PROFILES_ROOT)
    prediction.add_argument(
        "--row",
        type=_row,
        action="append",
        required=True,
        help=(
            "VCPUS[=MACHINE_TYPE[:TOPOLOGY]]; TOPOLOGY pdN = N data disks attached at create "
            "(pd2 and beyond: over the size's ACPI-variant profiles of that layout)"
        ),
    )
    prediction.add_argument(
        "--rtmr3", type=Path, help="the build's predicted RTMR3 (TDX)"
    )
    prediction.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "inputs":
            sectors = _read_gpt_prefix(args.disk)
            manifest = build_inputs(
                sectors=sectors,
                esp=args.esp,
                boot=args.boot,
                dbx_update=_read(args.dbx_update, "the dbx update"),
                kernel_release=args.kernel_release,
            )
            args.out.write_bytes(canonical_bytes(manifest))
            print(
                f"inputs_sha256 {sha256_hex(canonical_bytes(manifest))}",
                file=sys.stderr,
            )
            return 0
        rtmr3 = None
        if args.rtmr3 is not None:
            rtmr3 = (
                _read(args.rtmr3, "the RTMR3 prediction")
                .decode("ascii", "replace")
                .strip()
            )
        tee_type = args.tee_type
        secure_boot = (
            args.secure_boot or ("on" if tee_type == "sev-snp" else "off")
        ) == "on"
        document = predict(
            inputs=json.loads(_read(args.inputs, "the inputs manifest")),
            tee_type=tee_type,
            secure_boot=secure_boot,
            dbx_update=_read(args.dbx_update, "the dbx update"),
            index_bytes=_read(args.firmware_index, "the firmware index"),
            reference_uefi=args.reference_build,
            posture=development_posture(
                _read(args.build_identity, "the build-identity sidecar"),
                args.debug_build,
            ),
            era=args.era,
            rows=args.row,
            rtmr3=rtmr3,
            profiles_root=args.profiles_root,
        )
        args.out.write_bytes(canonical_bytes(document))
        print(
            f"prediction_sha256 {sha256_hex(canonical_bytes(document))}",
            file=sys.stderr,
        )
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"gcp-predict-measurements: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
