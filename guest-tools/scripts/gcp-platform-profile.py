#!/usr/bin/env python3
"""GCP per-shape platform profiles and the UEFI-defaults era.

The platform part of a GCP TDX RTMR0 (TD HOB, ACPI tables, firmware boot options) and the default
Secure Boot keys do not depend on the image; they are recorded once per shape from a stock image's
CCEL and combined with the image's predicted events into the signed RTMR0 template.
guest-tools/gcp-platform-profiles/README.md describes the files, disk topologies, ACPI host variants
and qualification status.

Subcommands (offline): ``capture profile`` and ``capture era`` re-derive content from a raw log,
``verify`` re-derives every profile and the era from the observations' logs, ``confirm`` appends an
image confirmation.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import re
import struct
import sys
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

PROFILE_SCHEMA = "chutes.gcp-platform-profile.v1"
ERA_SCHEMA = "chutes.gcp-uefi-era.v1"
STOCK_SCHEMA = "chutes.gcp-platform-stock-qualification.v1"
IMAGE_SCHEMA = "chutes.gcp-platform-image-confirmation.v1"

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "gcp-platform-profiles"
STOCK_QUALIFIED = "stock-qualified"
PROVISIONAL = "provisional"
OBSERVATION_KINDS = ("study-raw-log", "stock-capture")
INITIAL_STATES = ("none", "set")
ERA_VARIABLES = ("pk", "kek", "db", "dbx")

PROFILE_KEYS = frozenset(
    {
        "schema",
        "profile_id",
        "tee_type",
        "machine_type",
        "boot_disk_interface",
        "boot_device_path_prefix",
        "td_hob_digest",
        "acpi_digests",
        "boot0001",
        "boot0000",
        "uefi_defaults_era",
    }
)
# Disk layouts beyond the boot disk alone and the keys each adds to PROFILE_KEYS (``topology`` and
# one ``boot000<n>`` per data disk); BootOrder lists the image, Boot0001, the data disks, Boot0000.
TOPOLOGY_SPECS = {
    "pd1": {"disks": 1, "image": 3, "data": (2,)},
    "pd2": {"disks": 2, "image": 4, "data": (2, 3)},
    "pd2-attached": {"disks": 2, "image": 3, "data": (2, 4)},
    "pd1-detached": {"disks": 1, "image": 4, "data": (2,)},
}
TOPOLOGIES = tuple(TOPOLOGY_SPECS)
# The create-time topology each boot-order variant shares every load option with.
BOOT_ORDER_VARIANTS = {"pd1": ("pd1-detached",), "pd2": ("pd2-attached",)}


def topology_disks(topology: Optional[str]) -> int:
    """The number of data disks ``topology`` names (0 for the boot disk alone)."""
    return 0 if topology is None else TOPOLOGY_SPECS[topology]["disks"]


def data_option_names(topology: Optional[str]) -> list[str]:
    """The firmware's data-disk options of ``topology``, in namespace (and BootOrder) order."""
    if topology is None:
        return []
    return [f"Boot{number:04X}" for number in TOPOLOGY_SPECS[topology]["data"]]


TOPOLOGY_KEYS = {
    topology: frozenset(
        {"topology", *(name.lower() for name in data_option_names(topology))}
    )
    for topology in TOPOLOGIES
}
# An ACPI host variant (a host generation that serves other ACPI tables) adds exactly this key.
ACPI_VARIANT_KEY = "acpi_variant"
ERA_KEYS = frozenset({"schema", "era", *ERA_VARIABLES})
ERA_VALUE_KEYS = frozenset({"value", "sha256"})
STOCK_KEYS = frozenset({"schema", "subject", "subject_sha256", "observations"})
OBSERVATION_KEYS = frozenset(
    {
        "kind",
        "log_sha256",
        "stock_image",
        "image_initial_state",
        "zone",
        "date",
        "observed_uefi_sha384",
    }
)
IMAGE_KEYS = frozenset({"schema", "subject", "subject_sha256", "confirmations"})
CONFIRMATION_KEYS = frozenset(
    {"image", "provenance_sha256", "capture_sha256", "zone", "date"}
)

# TCG PC Client event types of the TDX RTMR0 platform part (the CCEL's MR index 1).
EV_NO_ACTION = 0x00000003
EV_SEPARATOR = 0x00000004
EV_PLATFORM_CONFIG_FLAGS = 0x0000000A
EV_EFI_VARIABLE_DRIVER_CONFIG = 0x80000001
EV_EFI_VARIABLE_BOOT = 0x80000002
EV_EFI_PLATFORM_FIRMWARE_BLOB2 = 0x8000000A
EV_EFI_HANDOFF_TABLES2 = 0x8000000B
CCEL_RTMR0_INDEX = 1
SHA384 = 0x000C

EFI_GLOBAL_VARIABLE = uuid.UUID("8be4df61-93ca-11d2-aa0d-00e098032b8c")
EFI_IMAGE_SECURITY_DATABASE = uuid.UUID("d719b2cb-3d3a-4596-a3bc-dad00e67656f")
ERA_VARIABLE_NAMES = {"pk": "PK", "kek": "KEK", "db": "db", "dbx": "dbx"}
ERA_VARIABLE_GUIDS = {
    "pk": EFI_GLOBAL_VARIABLE,
    "kek": EFI_GLOBAL_VARIABLE,
    "db": EFI_IMAGE_SECURITY_DATABASE,
    "dbx": EFI_IMAGE_SECURITY_DATABASE,
}
# The firmware's own platform events, in order, before the first boot application runs:
# (event type, UEFI variable name or None).
RTMR0_PLATFORM_SHAPE = (
    (EV_EFI_HANDOFF_TABLES2, None),
    (EV_EFI_PLATFORM_FIRMWARE_BLOB2, None),
    (EV_EFI_VARIABLE_DRIVER_CONFIG, "SecureBoot"),
    (EV_EFI_VARIABLE_DRIVER_CONFIG, "PK"),
    (EV_EFI_VARIABLE_DRIVER_CONFIG, "KEK"),
    (EV_EFI_VARIABLE_DRIVER_CONFIG, "db"),
    (EV_EFI_VARIABLE_DRIVER_CONFIG, "dbx"),
    (EV_SEPARATOR, None),
    (EV_PLATFORM_CONFIG_FLAGS, None),
    (EV_PLATFORM_CONFIG_FLAGS, None),
    (EV_PLATFORM_CONFIG_FLAGS, None),
    (EV_EFI_VARIABLE_BOOT, "BootOrder"),
    (EV_EFI_VARIABLE_BOOT, "Boot0002"),
    (EV_EFI_VARIABLE_BOOT, "Boot0001"),
    (EV_EFI_VARIABLE_BOOT, "Boot0000"),
)


def _topology_shape(topology: str) -> tuple:
    """The options are measured in BootOrder's order: the image's option, Boot0001, the data disks'
    options, Boot0000."""
    return RTMR0_PLATFORM_SHAPE[:12] + (
        (EV_EFI_VARIABLE_BOOT, f"Boot{TOPOLOGY_SPECS[topology]['image']:04X}"),
        (EV_EFI_VARIABLE_BOOT, "Boot0001"),
        *((EV_EFI_VARIABLE_BOOT, name) for name in data_option_names(topology)),
        (EV_EFI_VARIABLE_BOOT, "Boot0000"),
    )


RTMR0_PLATFORM_SHAPE_PD1 = _topology_shape("pd1")
PLATFORM_SHAPES = {
    None: RTMR0_PLATFORM_SHAPE,
    **{topology: _topology_shape(topology) for topology in TOPOLOGIES},
}
BOOT_ORDERS = {
    None: (2, 1, 0),
    **{
        topology: (spec["image"], 1, *spec["data"], 0)
        for topology, spec in TOPOLOGY_SPECS.items()
    },
}
NVME_NAMESPACE_NODE = (0x03, 0x17)
END_OF_DEVICE_PATH = bytes([0x7F, 0xFF, 0x04, 0x00])
_RIM_LOCATOR = re.compile(rb"/ovmf_x64_csm/([0-9a-f]{96})")
_PROFILE_ID_RE = re.compile(r"[a-z0-9][a-z0-9.-]{0,63}")
_ACPI_VARIANT_RE = re.compile(r"acpi[0-9]{1,3}")
_ERA_RE = re.compile(r"[a-z0-9][a-z0-9.-]{0,63}")
_MACHINE_TYPE_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_ZONE_RE = re.compile(r"[a-z]+-[a-z]+[0-9]+-[a-z]")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_HEX_RE = re.compile(r"(?:[0-9a-f]{2})+")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_HEX96_RE = re.compile(r"[0-9a-f]{96}")
MAX_LOG_BYTES = 16 * 1024 * 1024


class ProfileError(ValueError):
    """A malformed profile, era or record, or evidence that does not re-derive it."""


# --- canonical JSON and file IO ------------------------------------------------------------------


def canonical_bytes(document: dict[str, Any]) -> bytes:
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()


def document_sha256(document: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(document)).hexdigest()


def render(document: dict[str, Any]) -> str:
    """The committed form: sorted, indented, one trailing newline (hashes use canonical bytes)."""
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProfileError(f"{path}: unreadable JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ProfileError(f"{path}: expected a JSON object")
    return document


# --- the TCG log (the in-tree crypto-agile parser of tdx-ccel.py) --------------------------------


def _ccel_module():
    name = "_gcp_platform_profile_tdx_ccel"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name("tdx-ccel.py")
    )
    if spec is None or spec.loader is None:
        raise ProfileError("tdx-ccel.py is missing beside gcp-platform-profile.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_log(data: bytes) -> list:
    """Every event of a CCEL or a GCE vTPM ``binary_bios_measurements`` log (TCG2 crypto agile)."""
    if not data or len(data) > MAX_LOG_BYTES:
        raise ProfileError("event log is empty or exceeds the size limit")
    try:
        return _ccel_module().parse_event_log(data)
    except ValueError as exc:
        raise ProfileError(f"unparseable event log: {exc}") from exc


def uefi_variable(data: bytes) -> tuple[uuid.UUID, str, bytes]:
    """Decode a ``UEFI_VARIABLE_DATA`` event body into (vendor GUID, name, value)."""
    if len(data) < 32:
        raise ProfileError("UEFI_VARIABLE_DATA is truncated")
    name_length, data_length = struct.unpack_from("<QQ", data, 16)
    name_end = 32 + 2 * name_length
    if name_end + data_length != len(data):
        raise ProfileError("UEFI_VARIABLE_DATA lengths do not cover the event exactly")
    try:
        name = data[32:name_end].decode("utf-16-le")
    except UnicodeDecodeError as exc:
        raise ProfileError("UEFI_VARIABLE_DATA name is not UTF-16LE") from exc
    return uuid.UUID(bytes_le=data[:16]), name, data[name_end:]


def uefi_variable_data(guid: uuid.UUID, name: str, value: bytes) -> bytes:
    """The ``UEFI_VARIABLE_DATA`` the firmware measures for a configuration variable."""
    encoded = name.encode("utf-16-le")
    return guid.bytes_le + struct.pack("<QQ", len(name), len(value)) + encoded + value


def observed_uefi_sha384(events: Iterable) -> Optional[str]:
    """The firmware build an SP800-155 ``EV_NO_ACTION`` record names (a lookup hint only)."""
    for event in events:
        if event.event_type != EV_NO_ACTION:
            continue
        match = _RIM_LOCATOR.search(event.data)
        if match:
            return match.group(1).decode()
    return None


# --- content derivation --------------------------------------------------------------------------


def _topology(value: Optional[str]) -> Optional[str]:
    if value is not None and value not in TOPOLOGIES:
        raise ProfileError(f"unknown disk topology {value!r} (known: {TOPOLOGIES})")
    return value


def _acpi_variant(value: Optional[str]) -> Optional[str]:
    if value is not None and (
        not isinstance(value, str) or not _ACPI_VARIANT_RE.fullmatch(value)
    ):
        raise ProfileError(f"invalid ACPI variant {value!r} (acpi<n>)")
    return value


def profile_id_for(
    machine_type: str,
    topology: Optional[str] = None,
    acpi_variant: Optional[str] = None,
) -> str:
    """``tdx-<machine-type>``, then ``-<acpi variant>`` for an ACPI host variant, then
    ``-<topology>``: ``tdx-c3-standard-4``, ``tdx-c3-standard-4-acpi3-pd1``.
    """
    return (
        f"tdx-{machine_type}"
        + (f"-{_acpi_variant(acpi_variant)}" if acpi_variant else "")
        + (f"-{_topology(topology)}" if topology else "")
    )


def acpi_variant_ids(
    root: Path, machine_type: str, topology: Optional[str] = None
) -> list[str]:
    """The committed ACPI variant profiles of one machine type and topology, by variant id."""
    found = []
    for profile_id in profile_ids(root):
        profile = load_profile(root, profile_id)
        if (
            profile["machine_type"] == machine_type
            and profile.get("topology") == topology
            and ACPI_VARIANT_KEY in profile
        ):
            found.append((profile[ACPI_VARIANT_KEY], profile_id))
    return [profile_id for _variant, profile_id in sorted(found)]


def check_acpi_variant(base: dict[str, Any], variant: dict[str, Any]) -> None:
    """An ACPI variant differs from its base profile in its ACPI tables only: the same machine
    type, topology, TD HOB, boot options and era, other ``acpi_digests``."""
    if ACPI_VARIANT_KEY in base or ACPI_VARIANT_KEY not in variant:
        raise ProfileError(
            f"{variant['profile_id']} is no ACPI variant of {base['profile_id']}"
        )
    ignored = {"profile_id", "acpi_digests", ACPI_VARIANT_KEY}
    if {k: v for k, v in variant.items() if k not in ignored} != {
        k: v for k, v in base.items() if k not in ignored
    }:
        raise ProfileError(
            f"ACPI variant {variant['profile_id']} differs from {base['profile_id']} beyond "
            "its ACPI tables"
        )
    if variant["acpi_digests"] == base["acpi_digests"]:
        raise ProfileError(
            f"ACPI variant {variant['profile_id']} carries {base['profile_id']}'s ACPI tables"
        )


def check_acpi_sibling(source: dict[str, Any], variant: dict[str, Any]) -> None:
    """Two ACPI variants of one layout that has no base profile (a data-volume row's template and
    another host generation's profile of it) differ in their ACPI tables only: the same machine
    type, topology, TD HOB, boot options and era, another ``acpi_variant`` and other
    ``acpi_digests``."""
    if (
        ACPI_VARIANT_KEY not in source
        or ACPI_VARIANT_KEY not in variant
        or variant[ACPI_VARIANT_KEY] == source[ACPI_VARIANT_KEY]
    ):
        raise ProfileError(
            f"{variant['profile_id']} is no other ACPI variant of {source['profile_id']}'s layout"
        )
    ignored = {"profile_id", "acpi_digests", ACPI_VARIANT_KEY}
    if {k: v for k, v in variant.items() if k not in ignored} != {
        k: v for k, v in source.items() if k not in ignored
    }:
        raise ProfileError(
            f"ACPI variant {variant['profile_id']} differs from {source['profile_id']} beyond "
            "its ACPI tables"
        )
    if variant["acpi_digests"] == source["acpi_digests"]:
        raise ProfileError(
            f"ACPI variant {variant['profile_id']} carries {source['profile_id']}'s ACPI tables"
        )


def check_boot_order_variant(source: dict[str, Any], variant: dict[str, Any]) -> None:
    """A boot-order variant differs from its create-time profile in ``BootOrder`` only: ``variant``'s
    topology is one of ``source``'s boot-order variants, and the machine type, ACPI variant, TD HOB, ACPI
    tables, era, ``Boot0001``/``Boot0000`` and the data disks' load options (in namespace order, under
    their own numbers) are ``source``'s."""
    topology, layout = source.get("topology"), variant.get("topology")
    if layout not in BOOT_ORDER_VARIANTS.get(topology, ()):
        raise ProfileError(
            f"{variant['profile_id']} is no boot-order variant of {source['profile_id']}"
        )
    shared = set(PROFILE_KEYS) - {"profile_id"}
    if {key: variant[key] for key in shared} != {
        key: source[key] for key in shared
    } or (variant.get(ACPI_VARIANT_KEY) != source.get(ACPI_VARIANT_KEY)):
        raise ProfileError(
            f"boot-order variant {variant['profile_id']} differs from {source['profile_id']} beyond "
            "its BootOrder"
        )
    options = [variant[name.lower()] for name in data_option_names(layout)]
    if options != [source[name.lower()] for name in data_option_names(topology)]:
        raise ProfileError(
            f"boot-order variant {variant['profile_id']} carries other data-disk options than "
            f"{source['profile_id']}"
        )


def _rtmr0_platform_events(events: list, shape: tuple = RTMR0_PLATFORM_SHAPE) -> list:
    rtmr0 = [
        event
        for event in events
        if event.mr_index == CCEL_RTMR0_INDEX and event.event_type != EV_NO_ACTION
    ]
    if len(rtmr0) < len(shape):
        raise ProfileError(
            f"the CCEL's RTMR0 carries {len(rtmr0)} events; a GCE TDX platform part has "
            f"{len(shape)}"
        )
    for position, ((event_type, name), event) in enumerate(zip(shape, rtmr0)):
        if event.event_type != event_type:
            raise ProfileError(
                f"RTMR0 event {position} has type {event.event_type:#x}, expected "
                f"{event_type:#x} (an unknown GCE platform event shape)"
            )
        if SHA384 not in event.digests:
            raise ProfileError(f"RTMR0 event {position} carries no SHA-384 digest")
        if name is not None and uefi_variable(event.data)[1] != name:
            raise ProfileError(f"RTMR0 event {position} is not the {name} variable")
        if (
            event_type == EV_PLATFORM_CONFIG_FLAGS
            and event.data.rstrip(b"\0") != b"ACPI DATA"
        ):
            raise ProfileError(f"RTMR0 event {position} is not an ACPI DATA event")
    return rtmr0[: len(shape)]


def device_path_of_load_option(option: bytes) -> bytes:
    """The ``FilePathList`` of an ``EFI_LOAD_OPTION`` (attributes, length, description, path)."""
    if len(option) < 8:
        raise ProfileError("EFI_LOAD_OPTION is truncated")
    path_length = struct.unpack_from("<H", option, 4)[0]
    cursor = 6
    while True:
        if cursor + 2 > len(option):
            raise ProfileError("EFI_LOAD_OPTION description is not terminated")
        if option[cursor : cursor + 2] == b"\0\0":
            cursor += 2
            break
        cursor += 2
    path = option[cursor : cursor + path_length]
    if len(path) != path_length or not path.endswith(END_OF_DEVICE_PATH):
        raise ProfileError("EFI_LOAD_OPTION device path is truncated or unterminated")
    return path


def device_path_nodes(path: bytes) -> list[tuple[int, int, bytes]]:
    """A device path's nodes as (type, subtype, node bytes), its End node included."""
    nodes, cursor = [], 0
    while cursor + 4 <= len(path):
        node_type, subtype, length = struct.unpack_from("<BBH", path, cursor)
        if length < 4 or cursor + length > len(path):
            raise ProfileError("device path node length is invalid")
        nodes.append((node_type, subtype, path[cursor : cursor + length]))
        cursor += length
        if (node_type, subtype) == (0x7F, 0xFF):
            break
    if cursor != len(path) or not path.endswith(END_OF_DEVICE_PATH):
        raise ProfileError("device path is truncated or unterminated")
    return nodes


def with_nvme_namespace(path: bytes, namespace_id: int) -> bytes:
    """``path`` with its one NVMe namespace node's namespace id replaced (the data disk's
    firmware option is the boot disk's on the next namespace of the same controller)."""
    nodes = device_path_nodes(path)
    found = [
        index for index, node in enumerate(nodes) if node[:2] == NVME_NAMESPACE_NODE
    ]
    if len(found) != 1 or len(nodes[found[0]][2]) != 16:
        raise ProfileError("the device path carries no single NVMe namespace node")
    node = nodes[found[0]][2]
    nodes[found[0]] = (
        *NVME_NAMESPACE_NODE,
        node[:4] + struct.pack("<I", namespace_id) + node[8:],
    )
    return b"".join(node for _type, _subtype, node in nodes)


def derive_profile(
    log: bytes,
    *,
    machine_type: str,
    era: str,
    boot_disk_interface: str = "NVME",
    topology: Optional[str] = None,
    acpi_variant: Optional[str] = None,
) -> dict[str, Any]:
    """The profile content a stock VM's raw CCEL re-derives for ``machine_type`` and its disk
    ``topology`` (None: the boot disk alone; ``pd1``: one data disk attached at create), recorded
    as the ACPI host variant ``acpi_variant`` when given.
    """
    _topology(topology)
    _acpi_variant(acpi_variant)
    if not _MACHINE_TYPE_RE.fullmatch(machine_type):
        raise ProfileError(f"invalid machine type {machine_type!r}")
    if not _ERA_RE.fullmatch(era):
        raise ProfileError(f"invalid era id {era!r}")
    if boot_disk_interface != "NVME":
        raise ProfileError(
            "only the NVME boot-disk interface is profiled (the exporter's)"
        )
    platform = _rtmr0_platform_events(parse_log(log), PLATFORM_SHAPES[topology])
    hob, acpi = platform[0], platform[8:11]
    options = {}
    for event in platform[11:]:
        _guid, name, value = uefi_variable(event.data)
        # A boot variable's digest covers its load option only (EV_EFI_VARIABLE_BOOT).
        if hashlib.sha384(value).digest() != event.digests[SHA384]:
            raise ProfileError(
                f"the {name} event digest is not the sha384 of its value"
            )
        options[name] = value
    prefix = device_path_of_load_option(options["Boot0001"])[: -len(END_OF_DEVICE_PATH)]
    document = {
        "schema": PROFILE_SCHEMA,
        "profile_id": profile_id_for(machine_type, topology, acpi_variant),
        "tee_type": "tdx",
        "machine_type": machine_type,
        "boot_disk_interface": boot_disk_interface,
        "boot_device_path_prefix": prefix.hex(),
        "td_hob_digest": hob.digests[SHA384].hex(),
        "acpi_digests": [event.digests[SHA384].hex() for event in acpi],
        "boot0001": options["Boot0001"].hex(),
        "boot0000": options["Boot0000"].hex(),
        "uefi_defaults_era": era,
    }
    if topology is not None:
        order = BOOT_ORDERS[topology]
        if options["BootOrder"] != struct.pack(f"<{len(order)}H", *order):
            raise ProfileError(
                f"the {topology} log's BootOrder is not {','.join(f'{n:04X}' for n in order)}"
            )
        document["topology"] = topology
        for name in data_option_names(topology):
            document[name.lower()] = options[name].hex()
    if acpi_variant is not None:
        document[ACPI_VARIANT_KEY] = acpi_variant
    if topology is not None or acpi_variant is not None:
        validate_profile(document)
    return document


def era_variables(log: bytes) -> dict[str, bytes]:
    """PK, KEK, db and dbx as the firmware measured them (any register: CCEL RTMR0 or vTPM PCR7)."""
    found: dict[str, bytes] = {}
    for event in parse_log(log):
        if event.event_type != EV_EFI_VARIABLE_DRIVER_CONFIG:
            continue
        guid, name, value = uefi_variable(event.data)
        for key, variable in ERA_VARIABLE_NAMES.items():
            if name == variable and guid == ERA_VARIABLE_GUIDS[key]:
                if key in found:
                    raise ProfileError(f"the log measures {variable} more than once")
                found[key] = value
    missing = [ERA_VARIABLE_NAMES[key] for key in ERA_VARIABLES if key not in found]
    if missing:
        raise ProfileError(f"the log does not measure {', '.join(missing)}")
    return found


def era_document(era: str, values: dict[str, bytes]) -> dict[str, Any]:
    if not _ERA_RE.fullmatch(era):
        raise ProfileError(f"invalid era id {era!r}")
    document: dict[str, Any] = {"schema": ERA_SCHEMA, "era": era}
    for key in ERA_VARIABLES:
        document[key] = {
            "value": values[key].hex(),
            "sha256": hashlib.sha256(values[key]).hexdigest(),
        }
    return document


def derive_era(log: bytes, *, era: str, image_initial_state: str) -> dict[str, Any]:
    """The era content a stock boot re-derives: Google's defaults reach the log only on an image
    with no initial Secure Boot state, so its ``dbx`` half needs ``image_initial_state == none``.
    """
    if image_initial_state != "none":
        raise ProfileError(
            "an era's default dbx is re-derived only from an image with no initial state "
            "(an image that sets one measures its own dbx); verify its PK/KEK/db half instead"
        )
    return era_document(era, era_variables(log))


# --- strict document validation -------------------------------------------------------------------


def _hex(value: Any, *, where: str, pattern: re.Pattern = _HEX_RE) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ProfileError(f"{where}: expected lower-case hex")
    return value


def validate_profile(
    document: dict[str, Any], *, where: str = "profile"
) -> dict[str, Any]:
    topology = document.get("topology")
    if topology is not None and topology not in TOPOLOGIES:
        raise ProfileError(f"{where}: unknown topology {topology!r}")
    acpi_variant = document.get(ACPI_VARIANT_KEY)
    keys = (
        PROFILE_KEYS
        | TOPOLOGY_KEYS.get(topology, frozenset())
        | ({ACPI_VARIANT_KEY} if ACPI_VARIANT_KEY in document else frozenset())
    )
    if ACPI_VARIANT_KEY in document and (
        not isinstance(acpi_variant, str)
        or not _ACPI_VARIANT_RE.fullmatch(acpi_variant)
    ):
        raise ProfileError(f"{where}: acpi_variant must be acpi<n>")
    if set(document) != keys:
        raise ProfileError(
            f"{where}: keys must be exactly {sorted(keys)} "
            f"(missing {sorted(keys - set(document))}, "
            f"unknown {sorted(set(document) - keys)})"
        )
    if document["schema"] != PROFILE_SCHEMA or document["tee_type"] != "tdx":
        raise ProfileError(f"{where}: not a {PROFILE_SCHEMA} TDX profile")
    machine_type = document["machine_type"]
    if not isinstance(machine_type, str) or not _MACHINE_TYPE_RE.fullmatch(
        machine_type
    ):
        raise ProfileError(f"{where}: invalid machine_type")
    if document["profile_id"] != profile_id_for(
        machine_type, topology, acpi_variant
    ) or not _PROFILE_ID_RE.fullmatch(document["profile_id"]):
        raise ProfileError(
            f"{where}: profile_id must be tdx-<machine_type>"
            + (f"-{acpi_variant}" if acpi_variant else "")
            + (f"-{topology}" if topology else "")
        )
    if document["boot_disk_interface"] != "NVME":
        raise ProfileError(f"{where}: boot_disk_interface must be NVME")
    if not isinstance(document["uefi_defaults_era"], str) or not _ERA_RE.fullmatch(
        document["uefi_defaults_era"]
    ):
        raise ProfileError(f"{where}: invalid uefi_defaults_era")
    _hex(document["td_hob_digest"], where=f"{where}.td_hob_digest", pattern=_HEX96_RE)
    acpi = document["acpi_digests"]
    if not isinstance(acpi, list) or len(acpi) != 3:
        raise ProfileError(f"{where}: acpi_digests must list exactly three digests")
    for index, digest in enumerate(acpi):
        _hex(digest, where=f"{where}.acpi_digests[{index}]", pattern=_HEX96_RE)
    prefix = bytes.fromhex(
        _hex(
            document["boot_device_path_prefix"],
            where=f"{where}.boot_device_path_prefix",
        )
    )
    boot0001 = bytes.fromhex(_hex(document["boot0001"], where=f"{where}.boot0001"))
    _hex(document["boot0000"], where=f"{where}.boot0000")
    if device_path_of_load_option(boot0001) != prefix + END_OF_DEVICE_PATH:
        raise ProfileError(
            f"{where}: boot_device_path_prefix is not Boot0001's device path"
        )
    for namespace, name in enumerate(data_option_names(topology), start=2):
        key = name.lower()
        option = bytes.fromhex(_hex(document[key], where=f"{where}.{key}"))
        if device_path_of_load_option(option) != with_nvme_namespace(
            prefix + END_OF_DEVICE_PATH, namespace
        ):
            raise ProfileError(
                f"{where}: {key} is not Boot0001's device path on NVMe namespace {namespace}"
            )
    return document


def validate_era(document: dict[str, Any], *, where: str = "era") -> dict[str, Any]:
    if set(document) != ERA_KEYS:
        raise ProfileError(f"{where}: keys must be exactly {sorted(ERA_KEYS)}")
    if document["schema"] != ERA_SCHEMA:
        raise ProfileError(f"{where}: not a {ERA_SCHEMA} document")
    if not isinstance(document["era"], str) or not _ERA_RE.fullmatch(document["era"]):
        raise ProfileError(f"{where}: invalid era id")
    for key in ERA_VARIABLES:
        entry = document[key]
        if not isinstance(entry, dict) or set(entry) != ERA_VALUE_KEYS:
            raise ProfileError(f"{where}.{key}: keys must be exactly value and sha256")
        value = bytes.fromhex(_hex(entry["value"], where=f"{where}.{key}.value"))
        if _hex(entry["sha256"], where=f"{where}.{key}.sha256", pattern=_HEX64_RE) != (
            hashlib.sha256(value).hexdigest()
        ):
            raise ProfileError(f"{where}.{key}: sha256 does not match the value")
    return document


def validate_stock_record(document: dict[str, Any], *, where: str) -> dict[str, Any]:
    if set(document) != STOCK_KEYS or document["schema"] != STOCK_SCHEMA:
        raise ProfileError(f"{where}: not an exact {STOCK_SCHEMA} document")
    if not isinstance(document["subject"], str) or not _PROFILE_ID_RE.fullmatch(
        document["subject"]
    ):
        raise ProfileError(f"{where}: invalid subject")
    _hex(document["subject_sha256"], where=f"{where}.subject_sha256", pattern=_HEX64_RE)
    observations = document["observations"]
    if not isinstance(observations, list):
        raise ProfileError(f"{where}: observations must be a list")
    for index, observation in enumerate(observations):
        here = f"{where}.observations[{index}]"
        if not isinstance(observation, dict) or set(observation) != OBSERVATION_KEYS:
            raise ProfileError(
                f"{here}: keys must be exactly {sorted(OBSERVATION_KEYS)}"
            )
        if observation["kind"] not in OBSERVATION_KINDS:
            raise ProfileError(f"{here}: kind must be one of {OBSERVATION_KINDS}")
        if observation["image_initial_state"] not in INITIAL_STATES:
            raise ProfileError(f"{here}: image_initial_state must be none or set")
        _hex(observation["log_sha256"], where=f"{here}.log_sha256", pattern=_HEX64_RE)
        if (
            not isinstance(observation["stock_image"], str)
            or not observation["stock_image"]
        ):
            raise ProfileError(f"{here}: stock_image must name the image booted")
        if not isinstance(observation["zone"], str) or not _ZONE_RE.fullmatch(
            observation["zone"]
        ):
            raise ProfileError(f"{here}: invalid zone")
        if not isinstance(observation["date"], str) or not _DATE_RE.fullmatch(
            observation["date"]
        ):
            raise ProfileError(f"{here}: date must be YYYY-MM-DD")
        observed = observation["observed_uefi_sha384"]
        if observed is not None:
            _hex(observed, where=f"{here}.observed_uefi_sha384", pattern=_HEX96_RE)
    return document


def validate_image_record(document: dict[str, Any], *, where: str) -> dict[str, Any]:
    if set(document) != IMAGE_KEYS or document["schema"] != IMAGE_SCHEMA:
        raise ProfileError(f"{where}: not an exact {IMAGE_SCHEMA} document")
    _hex(document["subject_sha256"], where=f"{where}.subject_sha256", pattern=_HEX64_RE)
    confirmations = document["confirmations"]
    if not isinstance(confirmations, list):
        raise ProfileError(f"{where}: confirmations must be a list")
    for index, confirmation in enumerate(confirmations):
        here = f"{where}.confirmations[{index}]"
        if not isinstance(confirmation, dict) or set(confirmation) != CONFIRMATION_KEYS:
            raise ProfileError(
                f"{here}: keys must be exactly {sorted(CONFIRMATION_KEYS)}"
            )
        for key in ("provenance_sha256", "capture_sha256"):
            _hex(confirmation[key], where=f"{here}.{key}", pattern=_HEX64_RE)
        if not isinstance(confirmation["zone"], str) or not _ZONE_RE.fullmatch(
            confirmation["zone"]
        ):
            raise ProfileError(f"{here}: invalid zone")
        if not isinstance(confirmation["date"], str) or not _DATE_RE.fullmatch(
            confirmation["date"]
        ):
            raise ProfileError(f"{here}: date must be YYYY-MM-DD")
        if not isinstance(confirmation["image"], str) or not confirmation["image"]:
            raise ProfileError(f"{here}: image must name the confirming image")
    return document


# --- the profile set on disk ----------------------------------------------------------------------


def load_profile(root: Path, profile_id: str) -> dict[str, Any]:
    path = root / "profiles" / f"{profile_id}.json"
    return validate_profile(_read_json(path), where=str(path))


def load_era(root: Path, era: str) -> dict[str, Any]:
    path = root / "eras" / f"{era}.json"
    document = validate_era(_read_json(path), where=str(path))
    if document["era"] != era:
        raise ProfileError(f"{path}: names era {document['era']!r}")
    return document


def era_values(era_doc: dict[str, Any]) -> dict[str, bytes]:
    return {key: bytes.fromhex(era_doc[key]["value"]) for key in ERA_VARIABLES}


def load_stock_record(root: Path, subject: str) -> dict[str, Any]:
    path = root / "qualifications" / f"{subject}.stock.json"
    document = validate_stock_record(_read_json(path), where=str(path))
    if document["subject"] != subject:
        raise ProfileError(f"{path}: names subject {document['subject']!r}")
    return document


def _two_zones(observations: list[dict[str, Any]]) -> bool:
    return len(observations) >= 2 and len({item["zone"] for item in observations}) >= 2


def derived_status(
    record: dict[str, Any],
    *,
    subject_sha256: str,
    era: bool = False,
    rederived: Optional[list[Optional[dict[str, bool]]]] = None,
) -> dict[str, Any]:
    """The derived qualification of one subject (never stored).

    ``rederived`` (from ``verify``) lists, per observation, which halves its raw log re-derived
    (``{"content": bool}`` for a profile; ``{"pk_kek_db": bool, "dbx": bool | None}`` for an era,
    ``dbx`` ``None`` when the image had an initial state); without it the committed observations
    count as ``verify`` left them. A stale ``subject_sha256`` or a contradicting observation makes
    the subject provisional.
    """
    reasons: list[str] = []
    if record["subject_sha256"] != subject_sha256:
        reasons.append("the stock record names other content (subject_sha256)")
    observations = record["observations"]
    flags = rederived if rederived is not None else [None] * len(observations)

    def agrees(index: int, half: str) -> bool:
        flag = flags[index]
        return True if flag is None else bool(flag.get(half))

    for index, flag in enumerate(flags):
        if flag is not None and any(value is False for value in flag.values()):
            reasons.append(f"observation {index} re-derives other content")
    stock = [
        (index, item)
        for index, item in enumerate(observations)
        if item["kind"] == "stock-capture"
    ]
    if not era:
        counted = [item for index, item in stock if agrees(index, "content")]
        if not _two_zones(counted):
            reasons.append("fewer than two stock-capture observations from two zones")
        return {
            "status": PROVISIONAL if reasons else STOCK_QUALIFIED,
            "reasons": reasons,
        }
    keys = [item for index, item in stock if agrees(index, "pk_kek_db")]
    defaults = [
        item
        for index, item in stock
        if item["image_initial_state"] == "none" and agrees(index, "dbx")
    ]
    halves = {"pk_kek_db": _two_zones(keys), "dbx": _two_zones(defaults)}
    if not halves["pk_kek_db"]:
        reasons.append(
            "PK/KEK/db: fewer than two stock-capture observations from two zones"
        )
    if not halves["dbx"]:
        reasons.append(
            "default dbx: fewer than two stock-capture observations from two zones of images "
            "with no initial state"
        )
    return {
        "status": PROVISIONAL if reasons else STOCK_QUALIFIED,
        "halves": halves,
        "reasons": reasons,
    }


def profile_ids(root: Path) -> list[str]:
    return sorted(path.stem for path in (root / "profiles").glob("*.json"))


def era_ids(root: Path) -> list[str]:
    return sorted(path.stem for path in (root / "eras").glob("*.json"))


def qualification(root: Path, subject: str) -> dict[str, Any]:
    """The derived status of a profile or era from its committed stock record (build time)."""
    if (root / "profiles" / f"{subject}.json").is_file():
        content = load_profile(root, subject)
        era = False
    else:
        content = load_era(root, subject)
        era = True
    record = load_stock_record(root, subject)
    status = derived_status(record, subject_sha256=document_sha256(content), era=era)
    return {"subject": subject, "subject_sha256": document_sha256(content), **status}


# --- verify -----------------------------------------------------------------------------------------


def _evidence_index(evidence_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(evidence_dir.rglob("*")):
        if path.is_file() and path.stat().st_size <= MAX_LOG_BYTES:
            index.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    return index


def verify(root: Path, evidence_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Re-derive every profile and era from its observations' raw logs; return (statuses, errors)."""
    evidence = _evidence_index(evidence_dir)
    statuses: list[dict[str, Any]] = []
    errors: list[str] = []
    for profile_id in profile_ids(root):
        profile = load_profile(root, profile_id)
        load_era(root, profile["uefi_defaults_era"])
        record = load_stock_record(root, profile_id)
        flags: list[Optional[dict[str, bool]]] = []
        for index, observation in enumerate(record["observations"]):
            log = evidence.get(observation["log_sha256"])
            if log is None:
                errors.append(
                    f"{profile_id}: observation {index}'s raw log is not in {evidence_dir}"
                )
                flags.append({"content": False})
                continue
            rederived = derive_profile(
                log.read_bytes(),
                machine_type=profile["machine_type"],
                era=profile["uefi_defaults_era"],
                boot_disk_interface=profile["boot_disk_interface"],
                topology=profile.get("topology"),
                acpi_variant=profile.get(ACPI_VARIANT_KEY),
            )
            same = canonical_bytes(rederived) == canonical_bytes(profile)
            if not same:
                errors.append(
                    f"{profile_id}: observation {index} ({log.name}) re-derives other content"
                )
            flags.append({"content": same})
        status = derived_status(
            record, subject_sha256=document_sha256(profile), rederived=flags
        )
        statuses.append(
            {
                "subject": profile_id,
                "subject_sha256": document_sha256(profile),
                **status,
            }
        )
        image_path = root / "qualifications" / f"{profile_id}.image.json"
        if image_path.is_file():
            image = validate_image_record(_read_json(image_path), where=str(image_path))
            if image["subject"] != profile_id or image[
                "subject_sha256"
            ] != document_sha256(profile):
                errors.append(f"{image_path}: names other content")
    for era in era_ids(root):
        era_doc = load_era(root, era)
        values = era_values(era_doc)
        record = load_stock_record(root, era)
        flags = []
        for index, observation in enumerate(record["observations"]):
            log = evidence.get(observation["log_sha256"])
            if log is None:
                errors.append(
                    f"{era}: observation {index}'s raw log is not in {evidence_dir}"
                )
                flags.append({"pk_kek_db": False})
                continue
            observed = era_variables(log.read_bytes())
            keys_same = all(observed[key] == values[key] for key in ("pk", "kek", "db"))
            flag: dict[str, Any] = {"pk_kek_db": keys_same}
            if observation["image_initial_state"] == "none":
                flag["dbx"] = observed["dbx"] == values["dbx"]
            if not all(flag.values()):
                errors.append(
                    f"{era}: observation {index} ({log.name}) re-derives other content"
                )
            flags.append(flag)
        status = derived_status(
            record, subject_sha256=document_sha256(era_doc), era=True, rederived=flags
        )
        statuses.append(
            {"subject": era, "subject_sha256": document_sha256(era_doc), **status}
        )
    return statuses, errors


# --- confirm ----------------------------------------------------------------------------------------


def _capture_ccel(capture: dict[str, Any]) -> bytes:
    try:
        encoded = capture["capture"]["raw"]["ccel_event_log"]
        return base64.b64decode(encoded, validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise ProfileError(f"the capture evidence carries no CCEL: {exc}") from exc


def confirm(
    root: Path,
    *,
    profile_id: str,
    image: str,
    provenance: bytes,
    capture: bytes,
    zone: str,
    date: str,
) -> dict[str, Any]:
    """Append an image confirmation: the Chutes image's own signed capture shows the profile's
    firmware events. Never touches a profile, an era or a stock record.
    """
    profile = load_profile(root, profile_id)
    try:
        capture_document = json.loads(capture)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProfileError(f"the capture evidence is not JSON: {exc}") from exc
    observed = derive_profile(
        _capture_ccel(capture_document),
        machine_type=profile["machine_type"],
        era=profile["uefi_defaults_era"],
        boot_disk_interface=profile["boot_disk_interface"],
        topology=profile.get("topology"),
        acpi_variant=profile.get(ACPI_VARIANT_KEY),
    )
    if canonical_bytes(observed) != canonical_bytes(profile):
        raise ProfileError(
            f"the capture's firmware events are not profile {profile_id}'s"
        )
    path = root / "qualifications" / f"{profile_id}.image.json"
    subject_sha256 = document_sha256(profile)
    if path.is_file():
        document = validate_image_record(_read_json(path), where=str(path))
        if (
            document["subject"] != profile_id
            or document["subject_sha256"] != subject_sha256
        ):
            raise ProfileError(
                f"{path}: names other content; re-qualify before confirming"
            )
    else:
        document = {
            "schema": IMAGE_SCHEMA,
            "subject": profile_id,
            "subject_sha256": subject_sha256,
            "confirmations": [],
        }
    entry = {
        "image": image,
        "provenance_sha256": hashlib.sha256(provenance).hexdigest(),
        "capture_sha256": hashlib.sha256(capture).hexdigest(),
        "zone": zone,
        "date": date,
    }
    document["confirmations"].append(entry)
    validate_image_record(document, where=str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(document), encoding="utf-8")
    return document


# --- CLI ------------------------------------------------------------------------------------------


def _write_or_print(document: dict[str, Any], out: Optional[Path]) -> None:
    text = render(document)
    if out is None:
        sys.stdout.write(text)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(f"sha256 {document_sha256(document)}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GCP per-shape platform profiles and the UEFI-defaults era."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser(
        "capture", help="re-derive content from a stock VM's raw log"
    )
    capture.add_argument("kind", choices=("profile", "era"))
    capture.add_argument(
        "--log", type=Path, required=True, help="raw CCEL or binary_bios_measurements"
    )
    capture.add_argument("--era", required=True)
    capture.add_argument("--machine-type", help="the shape (profiles)")
    capture.add_argument("--boot-disk-interface", default="NVME")
    capture.add_argument(
        "--topology",
        choices=TOPOLOGIES,
        help=(
            "the stock VM's disk layout (pdN: N data disks attached at create; pd2-attached, "
            "pd1-detached: the boot-order variants)"
        ),
    )
    capture.add_argument(
        "--acpi-variant",
        help="record the log as this ACPI host variant (acpi<n>): its host served other ACPI tables",
    )
    capture.add_argument(
        "--image-initial-state",
        choices=INITIAL_STATES,
        help="the stock image's shieldedInstanceInitialState as read back (eras)",
    )
    capture.add_argument("--out", type=Path)
    verify_parser = commands.add_parser(
        "verify", help="re-derive every profile and the era"
    )
    verify_parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    verify_parser.add_argument("--evidence-dir", type=Path, required=True)
    verify_parser.add_argument("--json", action="store_true")
    confirm_parser = commands.add_parser("confirm", help="append an image confirmation")
    confirm_parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    confirm_parser.add_argument("--profile", required=True)
    confirm_parser.add_argument("--image", required=True)
    confirm_parser.add_argument("--provenance", type=Path, required=True)
    confirm_parser.add_argument("--capture", type=Path, required=True)
    confirm_parser.add_argument("--zone", required=True)
    confirm_parser.add_argument("--date", required=True)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "capture":
            log = args.log.read_bytes()
            if args.kind == "profile":
                if not args.machine_type:
                    raise ProfileError("capture profile needs --machine-type")
                document = derive_profile(
                    log,
                    machine_type=args.machine_type,
                    era=args.era,
                    boot_disk_interface=args.boot_disk_interface,
                    topology=args.topology,
                    acpi_variant=args.acpi_variant,
                )
            else:
                document = derive_era(
                    log,
                    era=args.era,
                    image_initial_state=args.image_initial_state or "",
                )
            _write_or_print(document, args.out)
            observed = observed_uefi_sha384(parse_log(log))
            print(f"observed_uefi_sha384 {observed}", file=sys.stderr)
            return 0
        if args.command == "verify":
            statuses, errors = verify(args.root, args.evidence_dir)
            if args.json:
                print(
                    json.dumps(
                        {"subjects": statuses, "errors": errors},
                        indent=2,
                        sort_keys=True,
                    )
                )
            else:
                for status in statuses:
                    print(
                        f"{status['subject']} {status['status']} {status['subject_sha256']}"
                    )
                    for reason in status["reasons"]:
                        print(f"  - {reason}")
                for error in errors:
                    print(f"error: {error}", file=sys.stderr)
            return 1 if errors else 0
        confirm(
            args.root,
            profile_id=args.profile,
            image=args.image,
            provenance=args.provenance.read_bytes(),
            capture=args.capture.read_bytes(),
            zone=args.zone,
            date=args.date,
        )
        return 0
    except (OSError, ProfileError) as exc:
        print(f"gcp-platform-profile: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
