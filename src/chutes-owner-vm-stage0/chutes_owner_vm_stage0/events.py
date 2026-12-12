"""The ownership, handover and rescue events and the register they extend.

Every event digest is H(``<label>\\0`` ‖ canonical(body)); H is SHA-384 into TDX RTMR3 (through the
tsm-mr extender ``tdx-rtmr-extend`` of the rtmr3-measure role) or SHA-256 into the GCE vTPM's PCR15
(the sha256 bank, TPM2_PCR_Extend). Extending follows the hardware rule register = H(register ‖
digest), which the owner's client (the Chutes SDK) replays before it verifies a quote.

``GET /owner-vm/v1/event-log`` serves ``{schema, register, algorithm, baseline, events: [{label,
digest, body_b64}]}``: the baseline is the boot-time register (TDX: the value rtmr3-extend.service
left, predicted for the release; PCR15: zero), digests lowercase hex, bodies standard base64 of
the canonical JSON that was hashed.

Bare-metal SEV-SNP has no runtime register: its binding is the per-launch HOST_DATA
(``snp_host_data``), and it serves no event log.
"""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path
from typing import Callable, Optional
from uuid import UUID

from chutes_owner_vm_stage0 import protocol

RTMR3_PATH = Path("/sys/class/misc/tdx_guest/measurements/rtmr3:sha384")
RTMR_EXTENDER = "/usr/local/bin/tdx-rtmr-extend"
TPM_DEVICE = "/dev/tpmrm0"
PCR15_SYSFS = Path("/sys/class/tpm/tpm0/pcr-sha256/15")
PCR_INDEX = 15

TPM_ST_NO_SESSIONS = 0x8001
TPM_ST_SESSIONS = 0x8002
TPM_CC_PCR_EXTEND = 0x00000182
TPM_CC_PCR_READ = 0x0000017E
TPM_RS_PW = 0x40000009
TPM_ALG_SHA256 = 0x000B


class RegisterError(RuntimeError):
    """The register could not be read or extended, or did not take the extension."""


def event_digest(label: str, body_bytes: bytes, algorithm: str) -> bytes:
    return hashlib.new(algorithm, label.encode("ascii") + b"\0" + body_bytes).digest()


def replay(baseline: bytes, digests, algorithm: str) -> bytes:
    value = bytes(baseline)
    for digest in digests:
        value = hashlib.new(algorithm, value + bytes(digest)).digest()
    return value


def snp_host_data(
    claim_key_set_sha256: str, vm_id: str, launch_generation: int
) -> bytes:
    """Bare-metal SEV-SNP: sha256(``chutes-owner-vm/v1/snp-host-data\\0`` ‖ H(set) (32 bytes) ‖
    vm_id (16 bytes) ‖ u64be(launch generation)); the host launcher passes the same value
    (``python3 -m chutes.guest --host-data``)."""
    return hashlib.sha256(
        protocol.SNP_HOST_DATA_LABEL.encode("ascii")
        + b"\0"
        + bytes.fromhex(claim_key_set_sha256)
        + UUID(vm_id).bytes
        + struct.pack(">Q", launch_generation)
    ).digest()


# --- registers ---------------------------------------------------------------------------------------


class TdxRtmr3:
    """TDX RTMR3 through tsm-mr: read ``rtmr3:sha384``, extend with ``tdx-rtmr-extend``."""

    name = "rtmr3"
    algorithm = "sha384"
    size = 48

    def __init__(
        self,
        *,
        path: Path = RTMR3_PATH,
        extender: str = RTMR_EXTENDER,
        run: Optional[Callable] = None,
    ):
        self.path = Path(path)
        self.extender = extender
        self._run = run

    def read(self) -> bytes:
        try:
            value = self.path.read_bytes()
        except OSError as exc:
            raise RegisterError("RTMR3 is unreadable") from exc
        if len(value) != self.size:
            raise RegisterError("RTMR3 is not 48 bytes")
        return value

    def extend(self, digest: bytes) -> None:
        if len(digest) != self.size:
            raise RegisterError("an RTMR3 extension is 48 bytes")
        import subprocess  # nosec B404 - the measured extender, fixed argv

        run = self._run or subprocess.run
        try:
            run(
                [self.extender, "--index", "3", "--data", bytes(digest).hex()],
                check=True,
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RegisterError("RTMR3 extension failed") from exc


def tpm_transact(device: str, command: bytes) -> bytes:
    """One raw TPM2 command on the resource-managed device; the whole response, or RegisterError
    when the device is unavailable, the response is short or the TPM answered an error.
    """
    try:
        fd = os.open(device, os.O_RDWR | os.O_CLOEXEC)
    except OSError as exc:
        raise RegisterError("the vTPM device is unavailable") from exc
    try:
        os.write(fd, command)
        response = os.read(fd, 4096)
    except OSError as exc:
        raise RegisterError("the vTPM command failed") from exc
    finally:
        os.close(fd)
    if len(response) < 10:
        raise RegisterError("the vTPM response is short")
    _tag, size, code = struct.unpack(">HII", response[:10])
    if size != len(response) or code != 0:
        raise RegisterError(f"the vTPM answered 0x{code:08x}")
    return response


class VtpmPcr15:
    """The GCE vTPM's PCR15 (sha256 bank): read from sysfs (or TPM2_PCR_Read), extend with a raw
    TPM2_PCR_Extend on the resource-managed device (no tpm2-tools in stage 0)."""

    name = "pcr15"
    algorithm = "sha256"
    size = 32

    def __init__(
        self, *, device: str = TPM_DEVICE, sysfs: Optional[Path] = PCR15_SYSFS
    ):
        self.device = device
        self.sysfs = Path(sysfs) if sysfs is not None else None

    def _transact(self, command: bytes) -> bytes:
        return tpm_transact(self.device, command)

    @staticmethod
    def extend_command(digest: bytes) -> bytes:
        auth = struct.pack(">IHBH", TPM_RS_PW, 0, 0, 0)
        body = (
            struct.pack(">I", PCR_INDEX)
            + struct.pack(">I", len(auth))
            + auth
            + struct.pack(">IH", 1, TPM_ALG_SHA256)
            + bytes(digest)
        )
        return (
            struct.pack(">HII", TPM_ST_SESSIONS, 10 + len(body), TPM_CC_PCR_EXTEND)
            + body
        )

    @staticmethod
    def read_command() -> bytes:
        select = bytearray(3)
        select[PCR_INDEX // 8] |= 1 << (PCR_INDEX % 8)
        body = struct.pack(">IHB", 1, TPM_ALG_SHA256, 3) + bytes(select)
        return (
            struct.pack(">HII", TPM_ST_NO_SESSIONS, 10 + len(body), TPM_CC_PCR_READ)
            + body
        )

    @staticmethod
    def parse_read(response: bytes) -> bytes:
        offset = 10 + 4  # header, pcrUpdateCounter
        (count,) = struct.unpack_from(">I", response, offset)
        offset += 4
        if count != 1:
            raise RegisterError("the vTPM read another selection")
        _alg, select_size = struct.unpack_from(">HB", response, offset)
        offset += 3 + select_size
        (digests,) = struct.unpack_from(">I", response, offset)
        offset += 4
        if digests != 1:
            raise RegisterError("the vTPM returned no PCR15 value")
        (size,) = struct.unpack_from(">H", response, offset)
        offset += 2
        value = response[offset : offset + size]
        if size != 32 or len(value) != 32:
            raise RegisterError("the PCR15 value is not 32 bytes")
        return bytes(value)

    def read(self) -> bytes:
        if self.sysfs is not None and self.sysfs.exists():
            try:
                text = self.sysfs.read_text(encoding="ascii").strip()
                value = bytes.fromhex(text)
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                raise RegisterError("PCR15 is unreadable") from exc
            if len(value) != self.size:
                raise RegisterError("PCR15 is not 32 bytes")
            return value
        return self.parse_read(self._transact(self.read_command()))

    def extend(self, digest: bytes) -> None:
        if len(digest) != self.size:
            raise RegisterError("a PCR15 extension is 32 bytes")
        self._transact(self.extend_command(digest))


# --- the log -------------------------------------------------------------------------------------------


class EventLog:
    """The events this boot extended, in order, over the boot-time baseline. ``register`` None is
    bare-metal SEV-SNP: no runtime register, no log (the claim-once state is the service's).
    """

    def __init__(self, register, baseline: Optional[bytes]):
        self.register = register
        self.baseline = bytes(baseline) if baseline is not None else None
        self.events: list = []  # (label, body bytes, digest)
        if register is not None and (
            self.baseline is None or len(self.baseline) != register.size
        ):
            raise ValueError("a register log needs a baseline of the register's size")

    @property
    def has_register(self) -> bool:
        return self.register is not None

    def expected(self) -> Optional[bytes]:
        if self.register is None or self.baseline is None:
            return None
        return replay(
            self.baseline,
            (digest for _l, _b, digest in self.events),
            self.register.algorithm,
        )

    def at_baseline(self) -> bool:
        """The register holds exactly the boot-time baseline (nothing extended yet)."""
        if self.register is None:
            return not self.events
        return not self.events and self.register.read() == self.baseline

    def extend(self, label: str, body: dict) -> None:
        if self.register is None:
            return
        raw = protocol.canonical(body)
        digest = event_digest(label, raw, self.register.algorithm)
        self.register.extend(digest)
        self.events.append((label, raw, digest))
        if self.register.read() != self.expected():
            raise RegisterError("the register does not replay to the extended events")

    def document(self) -> dict:
        if self.register is None or self.baseline is None:
            raise LookupError("this backend has no runtime register")
        return {
            "schema": protocol.EVENT_LOG_SCHEMA,
            "register": self.register.name,
            "algorithm": self.register.algorithm,
            "baseline": self.baseline.hex(),
            "events": [
                {"label": label, "digest": digest.hex(), "body_b64": protocol.b64(raw)}
                for label, raw, digest in self.events
            ],
        }
