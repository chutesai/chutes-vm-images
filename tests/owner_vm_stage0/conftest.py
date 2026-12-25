"""Fixtures for the owner-VM stage-0 tests (function-based; no test classes).

Fakes stand in for everything that needs a TEE, a disk or root: the register (RTMR3/PCR15), the
tools (cryptsetup, dmsetup, e2fsprogs, ip/wg, mount, dpkg-divert, systemctl), the owner volume and
the Chutes validator. The owner side signs with real Ed25519 keys exactly as the Chutes SDK does.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (
    REPO_ROOT / "src/chutes-owner-vm-stage0",
    REPO_ROOT / "src/chutes-vm-guest",
    REPO_ROOT / "src/chutes-agent",
    REPO_ROOT / "src/chutes-guest-common",
):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from chutes_owner_vm_stage0 import events, protocol  # noqa: E402
from chutes_owner_vm_stage0 import record as rec  # noqa: E402
from chutes_owner_vm_stage0 import volume as vol  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec, ed25519  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.utils import (  # noqa: E402
    decode_dss_signature,
)

VM_ID = "6f1c8f0e-4b8b-5f0e-9a1d-2b3c4d5e6f70"
SERVER_ID = "vm-" + "1" * 8 + "-1111-4111-8111-" + "1" * 12
RELEASE = "s0-2604.1"
BOOT_ID = "0d9c1d7e-1111-4222-8333-444455556666"
SPKI = "ab" * 32
BASELINE = bytes.fromhex("cd" * 48)


# --- the owner's keys and messages (the SDK's construction) ----------------------------------------


class Owner:
    def __init__(self):
        self.key = ed25519.Ed25519PrivateKey.generate()
        self.der = self.key.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        self.spki_sha256 = hashlib.sha256(self.der).hexdigest()
        self.key_set = [self.spki_sha256]
        self.key_set_sha256 = protocol.claim_key_set_sha256(self.key_set)
        self.volume_key = bytes(range(32))
        wg = (
            ed25519.Ed25519PrivateKey.generate()
        )  # any 32 bytes stand in for the X25519 key
        self.wireguard_public = protocol.b64(
            wg.public_key().public_bytes(
                serialization.Encoding.Raw, serialization.PublicFormat.Raw
            )
        )
        ssh = ed25519.Ed25519PrivateKey.generate()
        self.ssh_line = (
            ssh.public_key()
            .public_bytes(
                serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
            )
            .decode("ascii")
        )

    def sign(self, message: dict, key=None) -> dict:
        signed = dict(message)
        signed.pop("signature", None)
        signed["signature"] = protocol.b64(
            (key or self.key).sign(protocol.signing_bytes(signed))
        )
        return signed

    def claim(
        self,
        *,
        mode="first_claim",
        rescue=False,
        resume=False,
        spki=SPKI,
        header=None,
        source_sha256=None,
        vm_id=VM_ID,
        key_set=None,
        key=None,
        **changes,
    ) -> dict:
        message = {
            "schema": protocol.CLAIM_SCHEMA,
            "vm_id": vm_id,
            "mode": mode,
            "rescue": rescue,
            "resume_first_claim": resume,
            "nonce": "e" * 64,
            "stage0_spki_sha256": spki,
            "expected_header_sha256": header,
            "source_sha256": source_sha256,
            "claim_key_set": key_set if key_set is not None else list(self.key_set),
            "claim_key": protocol.b64(self.der),
        }
        message.update(changes)
        return self.sign(message, key)

    def keys(
        self,
        claim: dict,
        *,
        boot_id=BOOT_ID,
        floor=0,
        source="seed",
        key=None,
        **changes,
    ) -> dict:
        if source == "seed":
            source_value = {"type": "seed"}
        else:
            source_value = source
        message = {
            "schema": protocol.KEYS_SCHEMA,
            "vm_id": claim["vm_id"],
            "boot_id": boot_id,
            "claim_sha256": protocol.message_sha256(claim),
            "generation_floor": floor,
            "source": source_value,
            "volume_key": protocol.b64(self.volume_key),
            "authorized_keys": {"root": [self.ssh_line]},
            "wireguard_peers": [self.wireguard_public],
        }
        message.update(changes)
        return self.sign(message, key)

    def commit(self, result_sha256: str, *, rescue=False, key=None) -> dict:
        schema = protocol.RESCUE_COMMIT_SCHEMA if rescue else protocol.COMMIT_SCHEMA
        return self.sign({"schema": schema, "result_sha256": result_sha256}, key)


@pytest.fixture
def owner():
    return Owner()


@pytest.fixture(autouse=True)
def chowns(monkeypatch):
    """Stage 0 runs as root and sets owners explicitly; the tests record those calls instead."""
    import os

    calls = []
    if os.geteuid() != 0:
        monkeypatch.setattr(os, "fchown", lambda fd, uid, gid: calls.append((uid, gid)))
    return calls


def raw(message) -> bytes:
    return protocol.canonical(message)


# --- the claim token (the Chutes validator's construction) -----------------------------------------


class Issuer:
    def __init__(self):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.kid = hashlib.sha256(
            self.key.public_key().public_bytes(
                serialization.Encoding.DER,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        ).hexdigest()

    @property
    def keys(self) -> dict:
        return {self.kid: self.key.public_key()}

    def pem(self) -> bytes:
        return self.key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )

    def token(
        self,
        *,
        aud=SERVER_ID,
        vm_id=VM_ID,
        key_set_sha256=None,
        kid=True,
        lifetime=600,
        header_changes=None,
        payload_changes=None,
        key=None,
    ) -> str:
        def part(value) -> str:
            return (
                base64.urlsafe_b64encode(
                    json.dumps(value, separators=(",", ":")).encode()
                )
                .decode()
                .rstrip("=")
            )

        header = {"alg": "ES256", "typ": protocol.CLAIM_TOKEN_TYPE}
        if kid:
            header["kid"] = self.kid
        header.update(header_changes or {})
        now = int(time.time())
        payload = {
            "iss": "chutes",
            "purpose": protocol.CLAIM_PURPOSE,
            "aud": aud,
            "vm_id": vm_id,
            "claim_key_set_sha256": key_set_sha256,
            "iat": now,
            "exp": now + lifetime,
            "jti": uuid.uuid4().hex,
        }
        payload.update(payload_changes or {})
        signed = f"{part(header)}.{part(payload)}".encode()
        r, s = decode_dss_signature(
            (key or self.key).sign(signed, ec.ECDSA(hashes.SHA256()))
        )
        signature = (
            base64.urlsafe_b64encode(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
            .decode()
            .rstrip("=")
        )
        return f"{signed.decode()}.{signature}"


@pytest.fixture
def issuer():
    return Issuer()


# --- the register ----------------------------------------------------------------------------------


class FakeRegister:
    """An RTMR3 stand-in: SHA-384, extend = H(old ‖ digest), with knobs for a failing extender."""

    name = "rtmr3"
    algorithm = "sha384"
    size = 48

    def __init__(self, value: bytes = BASELINE):
        self.value = bytes(value)
        self.extended = []
        self.fail = False

    def read(self) -> bytes:
        return self.value

    def extend(self, digest: bytes) -> None:
        if self.fail:
            raise events.RegisterError("extension failed")
        self.extended.append(bytes(digest))
        self.value = hashlib.sha384(self.value + bytes(digest)).digest()


@pytest.fixture
def register():
    return FakeRegister()


# --- the tools -------------------------------------------------------------------------------------


class FakeRunner:
    """Records every command (argv, stdin) and answers from scripted results."""

    def __init__(self):
        self.calls = []
        self.results = {}
        self.fail = set()

    def answer(self, tool: str, stdout: bytes = b"", returncode: int = 0):
        self.results[tool] = vol.Completed(returncode, stdout)

    async def __call__(self, argv, *, stdin=None, pass_fds=(), check=True):
        argv = [str(a) for a in argv]
        self.calls.append((argv, bytes(stdin) if stdin is not None else None))
        keys = (" ".join(argv[:3]), " ".join(argv[:2]), argv[0])
        result = next(
            (self.results[k] for k in keys if k in self.results), vol.Completed(0, b"")
        )
        if any(k in self.fail for k in keys):
            result = vol.Completed(1, b"")
        if check and result.returncode:
            raise vol.CommandFailed(Path(argv[0]).name, result.returncode)
        return result

    def tools(self) -> list:
        return [argv[0] for argv, _stdin in self.calls]


@pytest.fixture
def runner():
    return FakeRunner()


# --- the owner volume ------------------------------------------------------------------------------


class FakeCopy:
    def __init__(
        self, header_sha256="aa" * 32, luks_uuid="0f1e2d3c-4b5a-4968-8776-655443322110"
    ):
        self.header_sha256 = header_sha256
        self.header_bytes = 16 * 1024 * 1024
        self.luks_uuid = luks_uuid
        self.closed = False

    def close(self):
        self.closed = True


class FakeVolume:
    """The owner volume as stage 0 sees it: a state (blank/luks2/other), the key it was formatted
    with, the generation record, ext4 counters and fsck answers; every operation recorded.
    """

    root_path = "/dev/mapper/owner-root"

    def __init__(
        self, state="blank", *, key=bytes(range(32)), record_=None, header="aa" * 32
    ):
        self.state = state
        self.key = key
        self.record = record_
        self.header = header
        self.ops = []
        self.counters_value = rec.Counters(100, 7)
        self.counters_after = rec.Counters(120, 8)
        self.fsck_codes = {"-p": 0, "-n": 0, "-f -p": 0}
        self.capacity = 30 * 1024**3
        self.written = bytearray()
        self.opened = False
        self.swap_header_at_keys = False
        self.inspections = 0
        # data-volumes/v1: owner-os's device number, which every data volume must differ from
        self.rdev = 259 << 20 | 2

    def device_number(self):
        return self.rdev

    async def inspect(self):
        self.inspections += 1
        self.ops.append("inspect")
        if self.state == "blank":
            return vol.VolumeView("blank")
        if self.state == "luks2":
            header = self.header
            if self.swap_header_at_keys and self.inspections > 1:
                header = "bb" * 32
            return vol.VolumeView("luks2", FakeCopy(header))
        return vol.VolumeView("other")

    async def format(self, key, progress=None):
        self.ops.append("format")
        self.format_progress = progress
        self.key = bytes(key)
        self.state = "luks2"
        self.record = None

    async def open(self, copy, key):
        self.ops.append("open")
        if bytes(key) != self.key:
            raise protocol.Refusal("key_rejected")
        self.opened = True

    async def map_root(self):
        self.ops.append("map_root")

    async def close(self):
        self.ops.append("close")
        self.opened = False

    def read_record(self):
        self.ops.append("read_record")
        if isinstance(self.record, Exception):
            raise self.record
        return self.record

    def write_record(self, record):
        self.ops.append(f"write_record:{record.generation}")
        self.record = record

    async def root_size(self):
        return self.capacity

    def root_reader(self):
        superblock = bytearray(2048)
        superblock[1024 + 0x38 : 1024 + 0x3A] = (0xEF53).to_bytes(2, "little")

        def read(length, offset):
            return bytes(superblock[offset : offset + length])

        return read

    async def counters(self):
        self.ops.append("counters")
        value = (
            self.counters_after
            if any(op.startswith("fsck") for op in self.ops)
            else self.counters_value
        )
        return value

    async def fsck(self, *flags):
        key = " ".join(flags)
        self.ops.append(f"fsck {key}")
        return self.fsck_codes.get(key, 0)

    async def grow_and_rename(self):
        self.ops.append("grow_and_rename")

    def copy_seed(self, seed):
        self.ops.append("copy_seed")
        self.written.extend(Path(seed).read_bytes())

    def root_writer(self):
        import contextlib

        @contextlib.contextmanager
        def writer():
            self.ops.append("root_writer")
            yield self.written.extend

        return writer()


def a_record(generation=3, counters=(100, 7), vm_id=VM_ID):
    return rec.Record(
        vm_id=vm_id,
        generation=generation,
        stage0_release=RELEASE,
        written_at=1,
        counters=rec.Counters(*counters),
    )


# --- the backend --------------------------------------------------------------------------------------


class FakeBackend:
    name = "bare-metal"
    tee_type = "tdx"
    identity_name = SERVER_ID
    gpu = False

    def __init__(self, *, key_set_sha256, launch_generation=4, gcp=False):
        self.gcp = gcp
        self.audience = "7351234567890" if gcp else SERVER_ID
        self.vm_id = None if gcp else VM_ID
        self.claim_key_set_sha256 = None if gcp else key_set_sha256
        self.launch_generation = None if gcp else launch_generation
        self.calls = []
        self.fail_ready = False
        self.refuse_ready = (
            None  # a Chutes validator final code: ready/seal raise protocol.LaunchRefused
        )
        self.netplans = 0

    async def ready(self, entry):
        self.calls.append(("ready", entry))
        if self.refuse_ready:
            raise protocol.LaunchRefused(self.refuse_ready)
        if self.fail_ready:
            raise RuntimeError("Chutes validator unreachable")

    async def seal(self):
        self.calls.append(("seal", None))
        if self.refuse_ready:
            raise protocol.LaunchRefused(self.refuse_ready)
        if self.fail_ready:
            raise RuntimeError("Chutes validator unreachable")

    def netplan(self):
        self.netplans += 1

    def identity_document(self):
        if self.gcp:
            raise LookupError("no identity route")
        return {
            "schema": "chutes.vm-owner-intent.v1",
            "vm_id": VM_ID,
            "owner_user_id": "o",
            "launch_generation": 4,
        }

    async def heartbeat_loop(self, refusal_of, working_of=None, disk_of=None):
        return None
