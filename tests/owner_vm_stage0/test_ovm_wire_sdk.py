"""Wire compatibility with the Chutes SDK's owner-VM client (``chutes.entrypoint.owner_vm``).

The real stage-0 apps of this tree are served over TLS and driven end to end by the SDK's
``OwnerVmClient`` inside the SDK's own test world (``tests/owner_vm_support.World``), with
:class:`Stage0Boot` in place of its ``FakeStage0``; only the hardware and the disk are fakes.

Cross-repository: it runs only when ``CHUTES_SDK_ROOT`` names a chutes-vm-sdk checkout carrying
``tests/owner_vm_support.py`` and the SDK's dependencies are importable, e.g.::

    CHUTES_SDK_ROOT=/path/to/chutes-vm-sdk \\
        PYTHONPATH=src/chutes-owner-vm-stage0:src/chutes-vm-guest:src/chutes-agent:src/chutes-guest-common:src/chutes-guest-services \\
        python -m pytest tests/owner_vm_stage0/test_ovm_wire_sdk.py
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import os
import secrets
import socket
import sys
import threading
import time
import uuid

import pytest

SDK_ROOT = os.environ.get("CHUTES_SDK_ROOT")
if not SDK_ROOT:
    pytest.skip(
        "CHUTES_SDK_ROOT names no chutes-vm-sdk checkout (cross-repo wire test)",
        allow_module_level=True,
    )
for _path in (SDK_ROOT, os.path.join(SDK_ROOT, "tests")):
    if _path not in sys.path:
        sys.path.append(_path)

sup = pytest.importorskip("owner_vm_support")
ovm = pytest.importorskip("chutes.entrypoint.owner_vm")
fw = pytest.importorskip("chutes.entrypoint.owner_vm_firmware")
img = pytest.importorskip("chutes.entrypoint.owner_vm_image")
st = pytest.importorskip("chutes.entrypoint.owner_vm_state")
uvicorn = pytest.importorskip("uvicorn")

from chutes_owner_vm_stage0 import (  # noqa: E402
    backend_bm,
    backend_gcp,
    events,
    image,
    integrate,
    protocol,
    service,
)

from .conftest import FakeRunner, FakeVolume, Issuer  # noqa: E402
from .test_ovm_integrate import owner_root  # noqa: E402

SERVER_ID = "vm-" + "2" * 8 + "-2222-4222-8222-" + "2" * 12


class Register:
    """RTMR3 (SHA-384) or PCR15 (SHA-256): extend = H(old ‖ digest)."""

    def __init__(self, algorithm: str, value: bytes):
        self.algorithm = algorithm
        self.name = "rtmr3" if algorithm == "sha384" else "pcr15"
        self.size = len(value)
        self.value = bytes(value)

    def read(self) -> bytes:
        return self.value

    def extend(self, digest: bytes) -> None:
        self.value = hashlib.new(self.algorithm, self.value + bytes(digest)).digest()


def snp_report(measurement_hex: str) -> bytes:
    """A version-3 SEV-SNP report carrying ``measurement`` (what the GCP firmware pre-read parses)."""
    report = bytearray(1184)
    report[0:4] = (3).to_bytes(4, "little")
    report[0x90 : 0x90 + 48] = bytes.fromhex(measurement_hex)
    return bytes(report)


class QuoteProvider:
    """``chutes_guest_services.providers.base.get_quote_provider`` stand-in for the public quote routes."""

    def __init__(self, world):
        self.world = world

    async def get_quote(self, nonce, *, cert_path=None, tag=None):
        return snp_report(self.world.stage0.firmware_measurement)


class TdQuoteProvider:
    """The TDX quote provider stand-in (GCP TDX): the guest services package's own
    ``TdxQuoteProvider`` computes the REPORTDATA (the real binding), and the TD quote around it is a v4
    quote of this boot's registers signed under the SDK world's test PCK chain.
    """

    def __init__(self, world):
        self.world = world
        self.calls = []

    async def get_quote(self, nonce, *, cert_path=None, tag=None):
        from chutes_guest_services.providers.tdx import TdxQuoteProvider

        report_data = TdxQuoteProvider()._build_report_data(nonce, cert_path, tag=tag)
        self.calls.append((nonce, cert_path, tag))
        world, boot = self.world, self.world.stage0
        body = {
            **{name: value.lower() for name, value in world.hw_tdx.items()},
            "rtmr3": boot.register.value.hex(),
            "mr_owner": world.mr_owner.lower(),
            "mr_config_id": sup.ZERO_MR.lower(),
            "mr_owner_config": sup.ZERO_MR.lower(),
            "xfam": sup.TDX_XFAM,
            "td_attributes": "0000001000000000",
            "report_data": report_data.lower(),
        }
        return sup.make_td_quote(body, world.pck)


def bare_metal_verified(world, launch_generation: int) -> dict:
    declaration = backend_bm.owner_declaration(
        [
            {
                "name": "os",
                "kind": "persistent",
                "mount_point": "/",
                "size_gb": 64,
                "required": True,
                "key_custody": "owner",
                "volume_id": str(uuid.uuid4()),
                "mode": "rw",
                "role": "os",
                "claim_key_set_sha256": world.key_set_hash,
            }
        ]
    )
    claims = {
        "server_id": SERVER_ID,
        "vm_workload_id": world.vm_id,
        "vm_artifact_id": world.selector["artifact_id"],
        "workload_owner_user_id": sup.OWNER,
        "vm_launch_generation": launch_generation,
        "tee_type": world.tee,
        "mount_declarations_sha256": hashlib.sha256(
            protocol.canonical([declaration])
        ).hexdigest(),
        "allowed_custody_policy_ids": [],
    }
    return {
        "claims": claims,
        "envelope": {"claims_sha256": "0" * 64},
        "mounts": [declaration],
        "declaration": declaration,
        "launch_reservation": "r.x",
        "endpoints": {"attest_port": 8443, "provision_port": 8444, "wg_port": 51820},
    }


def serve_tls(apps, cert_path, key_path):
    """Both listeners on one event loop in a thread, as ``service.serve`` runs them."""
    sockets, servers = [], []
    for app in apps:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sockets.append(sock)
        servers.append(
            uvicorn.Server(
                uvicorn.Config(
                    app,
                    ssl_certfile=str(cert_path),
                    ssl_keyfile=str(key_path),
                    log_level="warning",
                    lifespan="off",
                )
            )
        )

    async def main():
        await asyncio.gather(
            *(server.serve(sockets=[sock]) for server, sock in zip(servers, sockets))
        )

    thread = threading.Thread(target=asyncio.run, args=(main(),), daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not all(server.started for server in servers):
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the stage-0 listeners did not start")
        time.sleep(0.02)
    return thread, servers, [sock.getsockname()[1] for sock in sockets]


def recorded(app, requests):
    async def wrapper(scope, receive, send):
        if scope["type"] == "http":
            requests.append((scope["method"], scope["path"]))
        await app(scope, receive, send)

    return wrapper


class Stage0Boot:
    """One boot of this tree's stage 0 behind the SDK world's ``FakeStage0`` seam (the attributes the
    SDK's verifier stand-in and world read: ``spki``, ``cert_pem``, ``register_hex``,
    ``launch_generation``, ``firmware_measurement``, ``events``, ``requests``, ``stop``).
    """

    def __init__(self, world, *, launch_generation=None):
        from chutes_vm_guest.service import generate_identity

        self.world = world
        self.launch_generation = launch_generation
        self.firmware_measurement = sup.GCP_FIRMWARE
        self.requests = []
        self.log = []
        gcp = world.backend == "gcp"
        if not hasattr(world, "owner_volume"):
            # The disk and the owner OS on it persist across boots.
            world.owner_volume = FakeVolume("blank")
            world.owner_root = owner_root(world.tmp / "owner-disk")
            world.issuer = Issuer()
            world.runner = FakeRunner()
            world.runner.answer("dpkg-divert --root", b"")
            world.api_calls = []
            world.image_stream = None
        algorithm = {"rtmr3": "sha384", "vtpm-pcr15": "sha256"}.get(world.binding)
        if algorithm == "sha384":
            self.register = Register("sha384", bytes.fromhex(sup.BASELINE))
        elif algorithm == "sha256":
            self.register = Register("sha256", bytes(32))
        else:
            self.register = None
        event_log = events.EventLog(
            self.register, self.register.value if self.register else None
        )

        identity = world.tmp / f"boot-{secrets.token_hex(4)}"
        # The GCE instance the AK certificate names (the SDK world's TDX instance on GCP TDX).
        instance_id = str(getattr(world, "instance_id", sup.INSTANCE_ID))
        if gcp:
            self.backend = backend_gcp.GcpBackend({"tee_type": world.tee})
            self.backend._audience = instance_id  # the AK certificate's CN
        else:
            self.backend = backend_bm.BareMetalBackend(
                {}, bare_metal_verified(world, launch_generation)
            )
            self.backend.api = self._api
        self.spki = generate_identity(str(identity), self.backend.identity_name)
        self.cert_path, self.key_path = (
            identity / "identity.crt",
            identity / "identity.key",
        )
        self.cert_pem = self.cert_path.read_text()
        world.claim_token = world.issuer.token(
            aud=instance_id if gcp else SERVER_ID,
            vm_id=world.vm_id,
            key_set_sha256=world.key_set_hash,
            kid=not gcp,
        )
        seed = world.tmp / "seed.ext4"
        seed.write_bytes(b"seed-bytes")
        hooks = service.Hooks(
            prepare_root=self._prepare_root,
            configure_wireguard=self._wireguard,
            finish=self._record("finish"),
            drop_secrets=self._record("drop_secrets"),
            rescue_host_key=lambda: sup.RESCUE_KEY,
            rescue_access=lambda keys: self.log.append(("rescue_access", keys)),
            rescue_start=self._rescue_start,
            fetch=self._fetch,
            tls_context=lambda: None,
            owner_host_key=self._owner_host_key,
            after_commit_delay=0,
            unmount_root=self._record("unmount_root"),
        )
        self.stage0 = service.Stage0(
            release=world.booted_release,
            backend=self.backend,
            event_log=event_log,
            owner_volume=world.owner_volume,
            spki_sha256=self.spki,
            boot_id=str(uuid.uuid4()),
            token_keys=world.issuer.keys,
            seed_path=str(seed),
            run_command=world.runner,
            nextroot=world.owner_root,
            claimed_marker=identity / "claimed",
            hooks=hooks,
        )
        apps = [
            recorded(
                service.attestation_app(
                    self.stage0,
                    tee_type=world.tee,
                    cert_path=str(self.cert_path),
                    gcp=gcp,
                ),
                self.requests,
            ),
            recorded(service.owner_app(self.stage0), self.requests),
        ]
        self.thread, self.servers, (self.attest_port, self.owner_port) = serve_tls(
            apps, self.cert_path, self.key_path
        )
        self.port = self.attest_port

    # -- the seam the SDK world reads --

    @property
    def baseline(self):
        return (
            self.stage0.event_log.baseline.hex() if self.register is not None else None
        )

    def register_hex(self):
        return self.register.value.hex().upper() if self.register is not None else None

    @property
    def events(self):
        return [
            (label, raw, digest.hex())
            for label, raw, digest in self.stage0.event_log.events
        ]

    def stop(self):
        for server in self.servers:
            server.should_exit = True
        self.thread.join(10)

    # -- the side effects (recorded) --

    async def _api(self, path, body):
        self.world.api_calls.append((path, body))
        if path.endswith(("/ready", "/seal")):
            self.world.sealed = True
        return {"desired_state": "running"}

    def _record(self, name):
        async def step(*_args, **_kwargs):
            self.log.append(name)

        return step

    async def _prepare_root(self, **kwargs):
        self.log.append(
            ("prepare_root", kwargs["root_device"], kwargs["authorized_keys"])
        )

    async def _wireguard(self, private, peers, run):
        assert len(private) == 32
        self.log.append(("wireguard", list(peers)))

    async def _rescue_start(self, run, *, mount_clean, root_device):
        self.log.append(("rescue_start", mount_clean))

    def _fetch(self, url, *, context):
        self.log.append(("fetch", url))
        yield from self.world.image_stream

    async def _owner_host_key(self):
        with integrate.Root(str(self.world.owner_root)) as root:
            return integrate.host_key(root)


@pytest.fixture
def make_world(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "FakeStage0", Stage0Boot)
    worlds = []

    def make(**options):
        world = sup.World(tmp_path / f"w{len(worlds)}", monkeypatch, **options)
        original = world.connection_answer

        def connection_answer():
            # Two listeners (8443 public, 8444 owner), as stage 0 serves them.
            answer = original()
            answer["endpoint"].update(
                attest_port=world.stage0.attest_port, owner_port=world.stage0.owner_port
            )
            return answer

        world.connection_answer = connection_answer
        if world.tee == "sev-snp" and world.backend == "bare-metal":
            # The HOST_DATA the host launcher gives QEMU is the value stage 0's backend recomputes.
            world.host_data = (
                lambda generation: world.stage0.backend.expected_host_data()
                .hex()
                .upper()
            )
        worlds.append(world)
        return world

    yield make
    for world in worlds:
        world.close()


def client(world, **kwargs):
    kwargs.setdefault("sleep", lambda seconds: time.sleep(0.01))
    if world.backend == "gcp":
        kwargs.setdefault("firmware_root_der", sup.gce_pki()["root_der"])
    return world.client(**kwargs)


class Crash(BaseException):
    """A client process dying at a chosen point (not an exception the client handles)."""


def crash(*args, **kwargs):
    raise Crash()


def posts(boot, name):
    return [
        entry for entry in boot.requests if entry == ("POST", f"/owner-vm/v1/{name}")
    ]


def refused(code, function, *args, **kwargs):
    with pytest.raises(ovm.OwnerVmRefusal) as caught:
        function(*args, **kwargs)
    assert caught.value.code == code, caught.value
    return caught.value


# --- bare-metal TDX (RTMR3) ---------------------------------------------------------------------------


def test_bare_metal_tdx_first_claim_unlock_and_own_completion(make_world):
    world = make_world(backend="bare-metal", tee="tdx")
    outcome = client(world).run()
    assert outcome.kind == "unlocked"
    state = world.state()
    assert state["volume"]["state"] == "initialised"
    assert state["volume"]["generation_floor"] == 1
    assert state["pending_claim"]["committed"] is True
    boot = world.stage0
    assert [label for label, _, _ in boot.events] == [
        ovm.OWNERSHIP_EVENT,
        ovm.HANDOVER_EVENT,
    ]
    assert boot.stage0.stage == "handing_over" and "finish" in boot.log
    # The register the SDK replayed is the one stage 0 extended (the baseline before the claim, [own]
    # after it).
    rtmr3 = [
        manifest.measurements.rtmr3.upper() for manifest in world.verifier.manifests
    ]
    assert rtmr3[0] == sup.BASELINE.upper() and len(set(rtmr3)) == 2
    assert "event log: []" in world.lines and "event log: [own]" in world.lines
    assert f"identity: VM {sup.VM_ID} launch 1 (validator-signed claims)" in world.lines
    # Stage 0 took the SDK's keys: the owner's root key, the peer, the seed; its own integration ran.
    (prepared,) = [entry for entry in boot.log if entry[0] == "prepare_root"]
    assert prepared[2] == {"root": state["ssh"]["authorized_keys"]["root"]}
    assert world.owner_volume.written == bytearray(b"seed-bytes")
    with integrate.Root(str(world.owner_root)) as root:
        assert state["ssh"]["host_key"] == integrate.host_key(
            root
        )  # written by stage 0's integration
    assert (
        state["boot"]["server_public_key"]
        == boot.stage0.result["wireguard"]["server_public_key"]
    )
    # The guest authority was sealed with the G+1 fence.
    ((path, body),) = world.api_calls
    assert path == f"/vm/guest/{sup.VM_ID}/ready"
    assert (
        body["mounts"][0]["generation"] == 1
        and body["mounts"][0]["disk_generation"] == 0
    )
    assert body["mounts"][0]["luks_header_sha256"] == state["volume"]["header_sha256"]

    # A reconnect to the same boot is own completion: no claim, keys, result or commit.
    before = len(boot.requests)
    assert client(world).run().kind == "already_unlocked"
    after = boot.requests[before:]
    assert not [
        entry
        for entry in after
        if entry[0] == "POST" or entry[1] == "/owner-vm/v1/result"
    ]

    # A cold boot (a relaunch): unlock with the pinned header; generation +1; the floor in the keys.
    world.new_boot()
    assert client(world).run().kind == "unlocked"
    assert world.state()["volume"]["generation_floor"] == 2
    assert world.owner_volume.record.generation == 2
    assert world.stage0.stage0.claim.mode == "unlock"
    assert (
        world.state()["ssh"]["host_key"] == state["ssh"]["host_key"]
    )  # the persisted host key


def test_bare_metal_tdx_rescue_then_reconnect(make_world):
    world = make_world(backend="bare-metal", tee="tdx")
    assert client(world).run().kind == "unlocked"
    world.new_boot()
    outcome = client(world).run(rescue=True)
    assert outcome.kind == "rescue"
    state = world.state()
    assert (
        state["boot"]["rescue"] is True
        and state["ssh"]["rescue_host_key"] == sup.RESCUE_KEY
    )
    boot = world.stage0
    assert [label for label, _, _ in boot.events] == [
        ovm.OWNERSHIP_EVENT,
        ovm.RESCUE_EVENT,
    ]
    assert posts(boot, "rescue-commit") and not posts(boot, "commit")
    assert state["volume"]["generation_floor"] == 2
    assert boot.stage0.result["fs_check"] == "clean"
    assert "drop_secrets" in boot.log and ("rescue_start", True) in boot.log
    assert world.api_calls[-1][0] == f"/vm/guest/{sup.VM_ID}/seal"
    assert client(world).run().kind == "rescue_running"


def test_bare_metal_tdx_refusals_reach_the_sdk_as_codes(make_world):
    world = make_world(backend="bare-metal", tee="tdx")
    assert client(world).run().kind == "unlocked"
    # A whole-disk rollback: stage 0 refuses with the floor the SDK sent (generation_stale).
    world.new_boot()
    world.owner_volume.record = protocol_record(world, generation=0)
    refused("generation_stale", client(world).run)
    assert world.stage0.stage0.status()["refusal"] == "generation_stale"
    # A second claim of a boot is answered {"refusal": "claim_already_made"} (claim-once).
    world.new_boot()
    first = client(world)
    first._send_keys = crash
    with pytest.raises(Crash):
        first.run()
    message = ovm.build_claim(
        world.state(),
        mode="unlock",
        rescue=False,
        resume_first_claim=False,
        stage0_spki_sha256=world.stage0.spki,
        expected_header_sha256=world.state()["volume"]["header_sha256"],
    )
    guest = client(world).stage0_factory(world.connection_answer())
    with pytest.raises(ovm.Stage0Refused) as caught:
        guest.claim(ovm.pinned_context(world.stage0.cert_pem), message)
    assert caught.value.code == "claim_already_made"
    # A claim token for another VM is refused on every owner route with 401 claim_token_invalid.
    other = world.issuer.token(
        aud=SERVER_ID, vm_id=str(uuid.uuid4()), key_set_sha256=world.key_set_hash
    )
    guest = ovm.Stage0Client(
        "127.0.0.1", world.stage0.attest_port, world.stage0.owner_port, other, 5.0
    )
    with pytest.raises(ovm.Stage0Refused) as caught:
        guest.volume(ovm.pinned_context(world.stage0.cert_pem))
    assert caught.value.code == "claim_token_invalid"


def protocol_record(world, *, generation):
    from chutes_owner_vm_stage0 import record as rec

    current = world.owner_volume.record
    return rec.Record(
        vm_id=current.vm_id,
        generation=generation,
        stage0_release=current.stage0_release,
        written_at=current.written_at,
        counters=current.counters,
    )


def _sealed_image(tmp_path, size):
    plaintext = secrets.token_bytes(size)
    source_file, sealed = tmp_path / "plain.ext4", tmp_path / "plain.ext4.enc"
    source_file.write_bytes(plaintext)
    key = secrets.token_bytes(32)
    made = img.encrypt_file(source_file, sealed, key, "ubuntu-24.04")
    return sealed.read_bytes(), key, made


def _stage0_code(stream, key, made, capacity):
    from chutes_owner_vm_stage0.protocol import ImageSource, Refusal

    source = ImageSource(
        url="https://store.example/i",
        ciphertext_sha256=hashlib.sha256(stream).hexdigest(),
        plaintext_sha256=made["header"]["plaintext_sha256"],
        plaintext_bytes=made["header"]["plaintext_bytes"],
        header_sha256=made["header_sha256"],
        image_key=bytearray(key),
    )
    try:
        image.decrypt([stream], source, capacity=capacity, write=lambda data: None)
    except Refusal as refusal:
        return refusal.code
    return None


def _sdk_code(stream, key, made, capacity):
    import io

    try:
        img.decrypt_stream(
            io.BytesIO(stream),
            key,
            expected_header_sha256=made["header_sha256"],
            max_plaintext_bytes=capacity,
            write=lambda data: None,
        )
    except img.ImageRefusal as refusal:
        return refusal.code
    return None


def test_the_image_refusals_are_the_sdk_readers_codes(tmp_path):
    """Stage 0's AEAD reader refuses an SDK-sealed stream exactly where, and with the code, the SDK's
    reference reader does, and every code is one of stage 0's fixed refusal codes."""
    import struct

    stream, key, made = _sealed_image(tmp_path, img.CHUNK_BYTES + 777)
    header_end = 4 + struct.unpack(">I", stream[:4])[0]
    first = (
        header_end + 5 + struct.unpack(">I", stream[header_end + 1 : header_end + 5])[0]
    )
    flipped = bytearray(stream)
    flipped[header_end] = 1  # chunk 0 claims to be the last
    bad_flag = bytearray(stream)
    bad_flag[header_end] = 7
    tampered = bytearray(stream)
    tampered[first - 1] ^= 1
    cases = {
        "intact": (stream, 1 << 40),
        "cut inside a record": (stream[:-9], 1 << 40),
        "no last chunk": (stream[:first], 1 << 40),
        "trailing data": (stream + b"\x00", 1 << 40),
        "flipped last flag": (bytes(flipped), 1 << 40),
        "invalid flag": (bytes(bad_flag), 1 << 40),
        "tampered tag": (bytes(tampered), 1 << 40),
        "larger than the volume": (stream, img.CHUNK_BYTES),
        "header length zero": (struct.pack(">I", 0) + stream[4:], 1 << 40),
        "header length too long": (struct.pack(">I", 5000) + stream[4:], 1 << 40),
    }
    seen = {}
    for name, (value, capacity) in cases.items():
        ours, theirs = _stage0_code(value, key, made, capacity), _sdk_code(
            value, key, made, capacity
        )
        assert ours == theirs, (name, ours, theirs)
        seen[name] = ours
    assert seen["intact"] is None
    assert (
        seen["no last chunk"] == "image_truncated"
        and seen["trailing data"] == "image_trailing_data"
    )
    assert seen["larger than the volume"] == "image_too_large"
    assert {code for code in seen.values() if code} <= set(protocol.REFUSAL_CODES)
    # A wrong key or another header: the same codes.
    other_key = secrets.token_bytes(32)
    assert _stage0_code(stream, other_key, made, 1 << 40) == _sdk_code(
        stream, other_key, made, 1 << 40
    )
    other = dict(made, header_sha256="00" * 32)
    assert (
        _stage0_code(stream, key, other, 1 << 40)
        == _sdk_code(stream, key, other, 1 << 40)
        == ("image_header_mismatch")
    )


def test_an_sdk_encrypted_image_is_the_first_claim_source(make_world, tmp_path):
    world = make_world(backend="bare-metal", tee="tdx")
    plaintext = secrets.token_bytes(
        img.CHUNK_BYTES + 12345
    )  # two chunks, the last one short
    source_file, sealed = tmp_path / "root.ext4", tmp_path / "root.ext4.enc"
    source_file.write_bytes(plaintext)
    key = secrets.token_bytes(32)
    made = img.encrypt_file(source_file, sealed, key, "ubuntu-24.04")
    image_id = str(uuid.uuid4())
    source = {
        "type": "image",
        "os": "ubuntu-24.04",
        "image_id": image_id,
        "header_sha256": made["header_sha256"],
        "ciphertext_sha256": made["ciphertext_sha256"],
        "plaintext_sha256": made["header"]["plaintext_sha256"],
        "plaintext_bytes": made["header"]["plaintext_bytes"],
        "image_key": st.b64(key),
    }
    st.update(sup.VM_ID, lambda value: value.update(source=dict(source)))
    url = f"https://store.example/chutes-owner-vm/v1/images/u/{image_id}?sig=x"
    if hasattr(sup, "read_grant"):
        # The SDK's image broker: the store record, relayed as a read grant.
        record = sup.store_record(
            image_id,
            header_sha256=source["header_sha256"],
            ciphertext_sha256=source["ciphertext_sha256"],
            plaintext_sha256=source["plaintext_sha256"],
            plaintext_bytes=source["plaintext_bytes"],
            ciphertext_bytes=made["ciphertext_bytes"],
        )
        world.image_record = sup.read_grant(record, sup.VM_ID, url)
    else:
        world.image_record = {
            **{
                name: source[name]
                for name in (
                    "image_id",
                    "header_sha256",
                    "ciphertext_sha256",
                    "plaintext_sha256",
                    "plaintext_bytes",
                )
            },
            "download_url": url,
        }
    ciphertext = sealed.read_bytes()
    world.image_stream = [
        ciphertext[i : i + 65536] for i in range(0, len(ciphertext), 65536)
    ]
    assert client(world).run().kind == "unlocked"
    assert ("fetch", url) in world.stage0.log
    assert bytes(world.owner_volume.written) == plaintext
    assert (
        world.stage0.stage0.result["image_plaintext_sha256"]
        == source["plaintext_sha256"]
    )


# --- bare-metal SEV-SNP (HOST_DATA) -----------------------------------------------------------------


def test_bare_metal_snp_host_data_and_one_claim_per_launch(make_world):
    world = make_world(backend="bare-metal", tee="sev-snp")
    # The formula: stage 0's HOST_DATA is the SDK's for the same key set, VM and launch.
    assert events.snp_host_data(
        world.key_set_hash, sup.VM_ID, 7
    ).hex().upper() == ovm.snp_host_data(world.key_set_hash, sup.VM_ID, 7)
    assert client(world).run().kind == "unlocked"
    boot = world.stage0
    assert boot.events == [] and boot.stage0.status()["launch_generation"] == 1
    assert world.state()["instance"]["last_claimed_launch_generation"] == 1
    # No runtime register on bare-metal SEV-SNP: the SDK never reads a log; the route answers 404.
    assert ("GET", "/owner-vm/v1/event-log") not in boot.requests
    with pytest.raises(ovm.Stage0Unreachable):
        ovm.Stage0Client(
            "127.0.0.1", boot.attest_port, boot.owner_port, world.claim_token, 5.0
        ).event_log()
    # Own sealed launch: recognised without a second claim.
    assert client(world).run().kind == "already_unlocked"
    assert len(posts(boot, "claim")) == 1
    # A restarted stage 0 in the same launch answers locked again: the SDK claims a launch once.
    world.new_boot(relaunch=False)
    refused("launch_already_claimed", client(world).run)
    assert posts(world.stage0, "claim") == []
    world.new_boot()
    assert client(world).run().kind == "unlocked"
    assert world.state()["instance"]["last_claimed_launch_generation"] == 2


# --- GCP SEV-SNP (PCR15) --------------------------------------------------------------------------


@pytest.fixture
def gcp(make_world):
    world = make_world(backend="gcp", tee="sev-snp")
    blob, uefi = sup.endorsement(
        {4: sup.GCP_FIRMWARE.lower(), 8: "6e" * 48},
        endorsed_at=dt.datetime(2026, 6, 1, tzinfo=dt.timezone.utc),
    )
    sup.install_endorsement(fw.firmware_dir(), blob, uefi)
    return world


def test_gcp_snp_unlock_pcr15_and_an_in_place_reset(gcp, monkeypatch):
    import chutes_guest_services.providers.base as providers

    monkeypatch.setattr(providers, "get_quote_provider", lambda tee: QuoteProvider(gcp))
    outcome = client(gcp).run()
    assert outcome.kind == "unlocked"
    manifest = gcp.verifier.manifests[-1]
    assert (
        manifest.snp.measurement_upper() == sup.GCP_FIRMWARE.upper()
    )  # read through /snp/report
    label, _, digest = gcp.stage0.events[0]
    assert label == ovm.OWNERSHIP_EVENT
    assert manifest.snp.vtpm_pcrs["15"].upper() == ovm.replay(
        "00" * 32, [ovm.Event(label, {}, digest)], "sha256"
    )
    assert gcp.verifier.manifests[0].snp.vtpm_pcrs["15"] == "0" * 64
    assert gcp.state()["instance"]["instance_id"] == sup.INSTANCE_ID
    assert ("report", {"stage": "unlocked"}) in gcp.platform.calls
    assert ("GET", "/vm/identity") not in gcp.stage0.requests
    gcp.new_boot()  # GCP resets in place
    assert client(gcp).run().kind == "unlocked"
    assert gcp.state()["volume"]["generation_floor"] == 2


# --- GCP TDX (RTMR3) --------------------------------------------------------------------------------


@pytest.fixture
def gcp_tdx(make_world, monkeypatch):
    """A GCP TDX owner VM (c3-standard-4) on Google-endorsed firmware, in the SDK's test world: a
    real PZID as MR_OWNER, a test PCK chain, Google's host registry as a dict."""
    if not hasattr(sup, "make_td_quote"):
        pytest.skip("the SDK test world has no GCP TDX support (no make_td_quote)")
    world = make_world(backend="gcp", tee="tdx")
    world.hw_tdx.update(mrtd=sup.TDX_MRTD, rtmr0=sup.gcp_tdx_template_rtmr0())
    blob, binary, uefi = sup.tdx_endorsement(
        [(0, False, sup.TDX_MRTD)],
        endorsed_at=dt.datetime(2026, 6, 1, tzinfo=dt.timezone.utc),
        binary=sup.synthetic_tdvf(sup.TDX_CFV),
    )
    sup.install_tdx_build(fw.firmware_dir(), blob, binary, uefi)
    import chutes_guest_services.providers.base as providers

    world.td_quotes = TdQuoteProvider(world)
    monkeypatch.setattr(providers, "get_quote_provider", lambda tee: world.td_quotes)
    return world


def test_gcp_tdx_first_claim_unlock_rtmr3_and_an_in_place_reset(gcp_tdx):
    """The SDK's GCP TDX releaser against this tree's stage 0: the firmware pre-read and the Google host
    check read stage 0's own /tdx/quote route (REPORTDATA binds the nonce and the pinned TLS key), the
    ownership and handover events go to RTMR3, the instance is the PZID's, and no vTPM or SEV-SNP route
    is ever asked."""
    world = gcp_tdx
    assert client(world).run().kind == "unlocked"
    boot = world.stage0
    manifest = world.verifier.manifests[-1].measurements
    assert manifest.mrtd.upper() == sup.TDX_MRTD.upper()
    assert manifest.td_identity.pinned()["mr_owner"] == world.mr_owner.upper()
    assert (
        world.verifier.manifests[0].measurements.rtmr3.upper() == sup.BASELINE.upper()
    )
    assert [label for label, _, _ in boot.events] == [
        ovm.OWNERSHIP_EVENT,
        ovm.HANDOVER_EVENT,
    ]
    assert manifest.rtmr3.upper() == ovm.replay(
        sup.BASELINE, [ovm.Event(boot.events[0][0], {}, boot.events[0][2])], "sha384"
    )
    import json as _json

    ownership = _json.loads(boot.events[0][1])
    assert ownership["source_sha256"] is None  # the seed
    # Two /tdx/quote reads per boot (the firmware pre-read, the host check), both stage 0's own route.
    quotes = [entry for entry in boot.requests if entry == ("GET", "/tdx/quote")]
    assert len(quotes) == 2 and len(world.td_quotes.calls) == 2
    assert all(
        cert == str(boot.cert_path) for _nonce, cert, _tag in world.td_quotes.calls
    )
    assert not [
        path
        for _method, path in boot.requests
        if path in ("/vtpm/quote", "/snp/report", "/snp/cert-chain", "/vm/identity")
    ]
    from chutes.entrypoint import owner_vm_tdx as tdx

    assert world.registry_calls == [tdx.REGISTRY_BASE_URL + sup.TDX_PPID]
    assert world.state()["instance"]["instance_id"] == sup.TDX_INSTANCE_ID
    assert boot.stage0.status()["launch_generation"] is None
    # GCP resets in place: a new boot (a new TLS key, a new host check) unlocks with generation +1.
    world.new_boot()
    assert client(world).run().kind == "unlocked"
    assert world.state()["volume"]["generation_floor"] == 2
    assert world.stage0.stage0.claim.mode == "unlock"
    assert len(world.registry_calls) == 2


# --- the documents themselves --------------------------------------------------------------------


def test_the_stage0_documents_parse_under_the_sdk_validators(make_world):
    world = make_world(backend="bare-metal", tee="tdx")
    boot = world.stage0
    guest = ovm.Stage0Client(
        "127.0.0.1", boot.attest_port, boot.owner_port, world.claim_token, 5.0
    )
    context = ovm.pinned_context(boot.cert_pem)
    status = guest.status(context)
    assert status == {
        "stage": "locked",
        "boot_id": boot.stage0.boot_id,
        "release": sup.RELEASE,
        "launch_generation": 1,
        "refusal": None,
    }
    assert (
        ovm.parse_event_log(
            guest.event_log(),
            register="rtmr3",
            algorithm="sha384",
            baseline=sup.BASELINE,
        )
        == []
    )
    assert guest.volume(context) == {
        "state": "blank",
        "header_sha256": None,
        "header_bytes": None,
        "luks_uuid": None,
    }
    identity = guest.identity(context)
    assert identity["vm_id"] == sup.VM_ID and identity["owner_user_id"] == sup.OWNER
    assert identity["launch_generation"] == 1
    # An error is {"refusal": code} with a non-2xx status: the SDK raises it as that code.
    with pytest.raises(ovm.Stage0Refused) as caught:
        guest.result(context)
    assert caught.value.code == "result_not_ready"


# --- recovery from a pre-claim backup ---------------------------------------------------------------

PASSPHRASE = "correct horse battery"


def lose_and_restore(world, backup):
    st.delete(sup.VM_ID)
    return ovm.key_restore(
        backup, PASSPHRASE, platform=world.platform, echo=world.lines.append
    )


def test_bare_metal_tdx_recovery_from_a_pre_claim_backup(make_world):
    """The SDK's recover claim against stage 0: the restored state (no pins) claims the header stage 0
    reported; the owner's volume key opens it; the unlock runs in the same boot with the backup's
    floor; the result also names the generation record and the launch generation; the client re-pins
    and commits."""
    world = make_world(backend="bare-metal", tee="tdx")
    backup = world.tmp / "vm.backup"
    ovm.key_backup(sup.VM_ID, backup, PASSPHRASE)
    assert client(world).run().kind == "unlocked"
    world.new_boot()
    assert client(world).run().kind == "unlocked"  # generation 2 on the disk
    pins = {
        name: world.state()["volume"][name]
        for name in ("luks_uuid", "header_sha256", "header_bytes")
    }
    restored = lose_and_restore(world, backup)
    assert restored["volume"]["state"] == "unknown"
    world.new_boot()
    assert client(world).run().kind == "unlocked"
    boot = world.stage0
    assert boot.stage0.claim.mode == "recover"
    assert boot.stage0.claim.expected_header_sha256 == pins["header_sha256"]
    result = boot.stage0.result
    assert set(result) == protocol.RECOVERY_RESULT_KEYS
    assert result["generation_record"]["generation"] == 2
    assert result["generation_record"]["vm_id"] == sup.VM_ID
    assert result["launch_generation"] == boot.stage0.backend.launch_generation
    state = world.state()
    assert state["volume"]["state"] == "initialised"
    assert {name: state["volume"][name] for name in pins} == pins
    assert state["volume"]["generation_floor"] == 3
    assert [label for label, _, _ in boot.events] == [
        ovm.OWNERSHIP_EVENT,
        ovm.HANDOVER_EVENT,
    ]
    world.new_boot()
    assert client(world).run().kind == "unlocked"
    assert world.stage0.stage0.claim.mode == "unlock"


def test_a_recovery_with_another_key_is_refused_with_nothing_read(make_world):
    world = make_world(backend="bare-metal", tee="tdx")
    backup = world.tmp / "vm.backup"
    ovm.key_backup(sup.VM_ID, backup, PASSPHRASE)
    assert client(world).run().kind == "unlocked"
    lose_and_restore(world, backup)
    world.new_boot()
    world.owner_volume.key = (
        b"\x01" * 32
    )  # a swapped LUKS disk the owner's key does not open
    world.owner_volume.ops.clear()
    refused("key_rejected", client(world).run)
    assert "read_record" not in world.owner_volume.ops
    assert world.state()["volume"]["state"] == "unknown"
