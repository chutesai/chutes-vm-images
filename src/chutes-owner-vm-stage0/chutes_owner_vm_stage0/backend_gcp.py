"""GCP: SEV-SNP (n2d) and Intel TDX (c3); listeners and quote routes only.

No boot gate, claims, registration or heartbeat: Chutes reads ``/owner-vm/v1/status`` from outside
the VM and the owner's client reports the unlock. The claim token's ``aud`` is the
GCE instance id that stage 0 reads from its own Google-signed AK certificate (the subject CN; no
metadata server); its ``vm_id`` and ``claim_key_set_sha256`` name the VM and the owner's key set,
which the claim must equal. The owner volume is the disk attached as ``owner-os``; the network is
DHCP on the gVNIC: from boot by the image's baked ``05-owner-vm-stage0-gcp.network``
(systemd-networkd, before network-online.target), and for the owner OS by the handover's ``/run``
netplan (``netplan``, the NIC of the lease's default route).

**SEV-SNP.** The binding register is the vTPM's PCR15 (baseline zero), quoted by stage 0's own quoter,
which also prints the AK certificate (``chutes-vtpm-quote --print-ak-cert``). ``start`` first resets
the vTPM's dictionary-attack lockout with the quoter's ``--reset-lockout`` mode, once per boot and
before either listener exists (the service awaits ``start`` first and never restarts within a boot:
``Restart=no``, ``FailureAction=reboot-force``). No route runs that mode. A failed reset is logged
with the quoter's one bounded line and stage 0 goes on; quotes then fail as they would without it.

**TDX.** The binding register is RTMR3 (``events.TdxRtmr3``, as on bare metal) and the evidence is the TD
quote: the vTPM is outside the TD's TCB and is never evidence. Stage 0 uses it
only to read the AK certificate for the token's ``aud`` (anti-race, never evidence), straight from the
vTPM's NV index ``0x01c10000`` (go-tpm-tools ``GceAKCertNVIndexRSA``; present on c3 TDX) with
``TPM2_NV_ReadPublic`` and ``TPM2_NV_Read`` under the index's own empty authorization. The index is
``TPMA_NV_NO_DA``, so the read never touches the dictionary-attack counters: a TDX image carries no
quoter, no ``/vtpm/quote`` route and no lockout reset.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import struct
from typing import Callable, Optional

from chutes_owner_vm_stage0 import events, network, volume

VTPM_QUOTE_BIN = "/usr/local/bin/chutes-vtpm-quote"
# The reset is one TPM command; bounded like a quote (the route's 10 s).
LOCKOUT_RESET_TIMEOUT_SECONDS = 10.0
# The quoter's line is at most 200 bytes; the log keeps at most this much of anything it reports.
LOCKOUT_RESET_LOG_CHARS = 200
LOG = logging.getLogger("chutes-owner-vm-stage0")

# TDX: the GCE AK (RSA) certificate's NV index and the two TPM2 commands that read it.
GCE_AK_CERT_NV_INDEX = 0x01C10000
TPM_CC_NV_READ_PUBLIC = 0x00000169
TPM_CC_NV_READ = 0x0000014E
TPMA_NV_AUTHREAD = 1 << 18
TPMA_NV_NO_DA = 1 << 25
# Below every TPM's MAX_NV_BUFFER_SIZE (the reference value is 1024; c3's index reads in 1024-byte chunks).
NV_READ_CHUNK = 512
MAX_AK_CERT_BYTES = 4096


def instance_id_from_ak(ak_der: bytes) -> str:
    """The GCE instance id named by the AK certificate (subject CN, decimal)."""
    from cryptography import x509
    from cryptography.x509.oid import NameOID

    certificate = x509.load_der_x509_certificate(ak_der)
    names = certificate.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    if (
        len(names) != 1
        or not isinstance(names[0].value, str)
        or not names[0].value.isdigit()
    ):
        raise ValueError("the AK certificate names no instance id")
    value = names[0].value
    if str(int(value)) != value or int(value) > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("the AK certificate's instance id is not canonical")
    return value


def nv_read_public_command(index: int) -> bytes:
    return struct.pack(
        ">HIII", events.TPM_ST_NO_SESSIONS, 14, TPM_CC_NV_READ_PUBLIC, index
    )


def parse_nv_public(response: bytes, index: int) -> tuple[int, int]:
    """``(attributes, data size)`` of ``index`` from a TPM2_NV_ReadPublic response."""
    try:
        offset = 10
        (public_size,) = struct.unpack_from(">H", response, offset)
        offset += 2
        named, _name_alg, attributes, policy_size = struct.unpack_from(
            ">IHIH", response, offset
        )
        (size,) = struct.unpack_from(">H", response, offset + 12 + policy_size)
    except struct.error:
        raise events.RegisterError("the vTPM NV public area is short") from None
    if named != index or public_size != 14 + policy_size:
        raise events.RegisterError("the vTPM answered another NV index")
    return attributes, size


def nv_read_command(index: int, size: int, offset: int) -> bytes:
    """TPM2_NV_Read of ``size`` bytes at ``offset``, authorized by the index itself (an empty password
    session, TPM_RS_PW)."""
    auth = struct.pack(">IHBH", events.TPM_RS_PW, 0, 0, 0)
    body = (
        struct.pack(">II", index, index)
        + struct.pack(">I", len(auth))
        + auth
        + struct.pack(">HH", size, offset)
    )
    return (
        struct.pack(">HII", events.TPM_ST_SESSIONS, 10 + len(body), TPM_CC_NV_READ)
        + body
    )


def parse_nv_read(response: bytes) -> bytes:
    try:
        (length,) = struct.unpack_from(">H", response, 14)  # header, parameterSize
    except struct.error:
        raise events.RegisterError("the vTPM NV read is short") from None
    data = response[16 : 16 + length]
    if len(data) != length:
        raise events.RegisterError("the vTPM NV read is short")
    return bytes(data)


def read_ak_certificate(
    transact: Callable[[bytes], bytes], index: int = GCE_AK_CERT_NV_INDEX
) -> bytes:
    """The DER of the GCE AK certificate in the vTPM's NV ``index`` (TDX; no quoter)."""
    attributes, size = parse_nv_public(transact(nv_read_public_command(index)), index)
    if not attributes & TPMA_NV_AUTHREAD or not attributes & TPMA_NV_NO_DA:
        raise events.RegisterError(
            "the AK certificate index is not readable by its own authorization outside "
            "dictionary-attack protection"
        )
    if not 1 <= size <= MAX_AK_CERT_BYTES:
        raise events.RegisterError("the AK certificate index has no certificate size")
    data = b""
    while len(data) < size:
        count = min(NV_READ_CHUNK, size - len(data))
        chunk = parse_nv_read(transact(nv_read_command(index, count, len(data))))
        if len(chunk) != count:
            raise events.RegisterError("the vTPM NV read returned another length")
        data += chunk
    return data


class GcpBackend:
    name = "gcp"
    launch_generation = None
    vm_id: Optional[str] = None
    claim_key_set_sha256: Optional[str] = None
    identity_name = "owner-vm-stage0"
    sealed = False
    gpu = False

    def __init__(
        self,
        settings: dict,
        *,
        run_command=volume.run,
        tpm: Optional[Callable[[bytes], bytes]] = None,
    ):
        if settings["tee_type"] not in ("sev-snp", "tdx"):
            raise ValueError("a GCP owner VM is SEV-SNP or TDX")
        self.settings = settings
        self.tee_type = settings["tee_type"]
        self.run = run_command
        self.tpm = tpm or (
            lambda command: events.tpm_transact(events.TPM_DEVICE, command)
        )
        self._audience: Optional[str] = None

    @property
    def audience(self) -> str:
        if self._audience is None:
            raise RuntimeError("the instance id is not read yet")
        return self._audience

    async def start(self, spki: str, *, quote=None) -> Optional[str]:
        if self.tee_type == "tdx":
            ak = await asyncio.to_thread(read_ak_certificate, self.tpm)
        else:
            await self.reset_lockout()
            result = await self.run([VTPM_QUOTE_BIN, "--print-ak-cert"])
            ak = base64.b64decode(result.stdout.strip(), validate=True)
        self._audience = instance_id_from_ak(ak)
        return None

    async def reset_lockout(self) -> bool:
        """``chutes-vtpm-quote --reset-lockout`` (TPM2_DictionaryAttackLockReset with the empty
        lockout auth). True when it succeeded; a non-zero exit, a timeout or a spawn error is logged
        (the quoter's stderr is one bounded line naming the TPM's answer, no secret) and is False,
        never raised: the start goes on."""
        from chutes_guest_services.providers.base import run_bounded_subprocess

        try:
            code, _out, err = await run_bounded_subprocess(
                [VTPM_QUOTE_BIN, "--reset-lockout"], LOCKOUT_RESET_TIMEOUT_SECONDS
            )
        except Exception as exc:  # noqa: BLE001 - a failed reset never stops the start
            detail = f"{type(exc).__name__}: {exc}"
            LOG.warning(
                "vTPM lockout reset failed: %s", detail[:LOCKOUT_RESET_LOG_CHARS]
            )
            return False
        if code != 0:
            line = err.decode("utf-8", "replace").strip()[:LOCKOUT_RESET_LOG_CHARS]
            LOG.warning("vTPM lockout reset failed (exit %s): %s", code, line)
            return False
        LOG.info("vTPM dictionary-attack lockout reset")
        return True

    async def resolve_volume(self, stack):
        device = await volume.gcp_owner_device(self.run)
        fd = volume._open_block(device)
        stack.callback(os.close, fd)
        return fd

    def netplan(self) -> None:
        network.write_netplan(network.netplan_for_gcp())

    async def heartbeat_loop(self, refusal_of, working_of=None, disk_of=None) -> None:
        return None

    async def ready(self, mount_entry: dict) -> None:
        return None

    async def seal(self) -> None:
        return None

    def identity_document(self) -> dict:
        raise LookupError("GCP identity is the Google-signed AK, not a route")

    def expected_host_data(self):
        return None
