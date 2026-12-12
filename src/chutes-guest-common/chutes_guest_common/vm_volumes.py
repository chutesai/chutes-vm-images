"""Stable BYOVM block identifiers: a 20-character disk serial derived from each volume UUID."""

import hashlib
from collections.abc import Iterable
from uuid import UUID

_SERIAL_DOMAIN = b"chutes.vm-volume.serial.v1\0"


def vm_volume_serial(volume_id: str) -> str:
    """Derive only a device lookup name; signed and durable identities remain UUIDs."""
    if not isinstance(volume_id, str):
        raise ValueError("VM volume identity must be a canonical UUID")
    try:
        canonical = str(UUID(volume_id))
    except ValueError as exc:
        raise ValueError("VM volume identity must be a canonical UUID") from exc
    if canonical != volume_id:
        raise ValueError("VM volume identity must be a canonical UUID")
    return hashlib.sha256(_SERIAL_DOMAIN + volume_id.encode("ascii")).hexdigest()[:20]


def vm_volume_serials(volume_ids: Iterable[str]) -> dict[str, str]:
    """Reject duplicate UUIDs or derived serials before any guest disk is touched."""
    result = {}
    serials = set()
    for volume_id in volume_ids:
        if len(result) >= 16:
            raise ValueError("VM data volume identities must be bounded and unique")
        serial = vm_volume_serial(volume_id)
        if volume_id in result or serial in serials:
            raise ValueError("VM data volume serials must be unique")
        result[volume_id] = serial
        serials.add(serial)
    return result


def vm_volume_by_id(serial: str) -> str:
    """The standard udev SCSI VPD 0x83 id for our explicit QEMU vendor/model."""
    if serial != "chutes-storage" and (
        len(serial) != 20 or any(c not in "0123456789abcdef" for c in serial)
    ):
        raise ValueError("VM volume serial must be 20 lowercase hexadecimal characters")
    return "scsi-0QEMU_QEMU_HARDDISK_" + serial
