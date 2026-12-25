"""The stage-0 state machine over its HTTP routes: the order of the claim checks (claim-once,
claim-check, volume-check, ownership-event; see docs/owner-vm.md), the keys check, commit and
rescue-commit, every refusal code stage 0 can answer, extension only at ownership-event (then the
handover or rescue event), the rescue order, the claim-token binding, idempotent commits and the
attempt limit."""

import base64
import errno
import hashlib
import json

import httpx
import pytest
from chutes_owner_vm_stage0 import events, protocol
from chutes_owner_vm_stage0 import record as rec
from chutes_owner_vm_stage0 import service
from chutes_owner_vm_stage0 import volume as vol
from chutes_owner_vm_stage0.protocol import Refusal

from .conftest import (
    BASELINE,
    BOOT_ID,
    RELEASE,
    SPKI,
    VM_ID,
    FakeBackend,
    FakeRegister,
    FakeVolume,
    a_record,
    raw,
)
from .test_ovm_integrate import owner_root

OWNER_HOST_KEY = (
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOwnerHostKeyOwnerHostKeyOwnerHostKey00"
)
RESCUE_HOST_KEY = (
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIRescueHostKeyRescueHostKeyRescueHost00"
)
SERVER_PUBLIC = base64.b64encode(b"\x07" * 32).decode()


class Harness:
    def __init__(
        self,
        tmp_path,
        owner,
        issuer,
        runner,
        *,
        volume=None,
        gcp=False,
        tee_type=None,
        register=None,
        start_refusal=None,
    ):
        self.owner, self.issuer, self.runner = owner, issuer, runner
        self.backend = FakeBackend(key_set_sha256=owner.key_set_sha256, gcp=gcp)
        self.register = register or FakeRegister()
        self.volume = volume or FakeVolume("blank")
        self.nextroot = owner_root(tmp_path)
        self.log = []
        self.seed = tmp_path / "seed.ext4"
        self.seed.write_bytes(b"seed-bytes")
        hooks = service.Hooks(
            prepare_root=self.prepare_root,
            integrate=self.integrate,
            configure_wireguard=self.wireguard,
            server_key=lambda: (bytearray(b"\x05" * 32), SERVER_PUBLIC),
            finish=self.finish,
            drop_secrets=self.drop_secrets,
            rescue_host_key=lambda: (
                self.log.append("rescue_host_key"),
                RESCUE_HOST_KEY,
            )[1],
            rescue_access=lambda keys: self.log.append(("rescue_access", keys)),
            rescue_start=self.rescue_start,
            fetch=self.fetch,
            tls_context=lambda: None,
            owner_host_key=self.owner_host_key,
            after_commit_delay=0,
            unmount_root=self.unmount_root,
        )
        self.stream = None
        self.stage0 = service.Stage0(
            release=RELEASE,
            backend=self.backend,
            event_log=events.EventLog(self.register, self.register.value),
            owner_volume=self.volume,
            spki_sha256=SPKI,
            boot_id=BOOT_ID,
            token_keys=issuer.keys,
            seed_path=str(self.seed),
            run_command=runner,
            nextroot=self.nextroot,
            claimed_marker=tmp_path / f"secrets-{id(self)}" / "claimed",
            hooks=hooks,
            start_refusal=start_refusal,
        )
        # GCP is SEV-SNP unless named (the harness's PCR15 tests); bare metal TDX unless named.
        self.tee_type = tee_type or ("sev-snp" if gcp else "tdx")
        self.attest = service.attestation_app(
            self.stage0, tee_type=self.tee_type, cert_path="/x", gcp=gcp
        )
        self.owner_app = service.owner_app(self.stage0)
        aud = "7351234567890" if gcp else self.backend.audience
        self.token = issuer.token(
            aud=aud, key_set_sha256=owner.key_set_sha256, kid=not gcp
        )

    async def prepare_root(self, **kwargs):
        self.log.append(
            ("prepare_root", kwargs["root_device"], kwargs["authorized_keys"])
        )
        kwargs["write_netplan"]()

    async def integrate(self, root, run):
        self.log.append("integrate")
        return {"host_key": OWNER_HOST_KEY, "os_release": {}}

    async def wireguard(self, private, peers, run):
        self.log.append(("wireguard", bytes(private), list(peers)))

    async def finish(self, run):
        self.log.append("finish")

    async def drop_secrets(self, run):
        self.log.append("drop_secrets")

    async def rescue_start(self, run, *, mount_clean, root_device):
        self.log.append(("rescue_start", mount_clean))

    def fetch(self, url, *, context):
        self.log.append(("fetch", url))
        if isinstance(self.stream, Exception):
            raise self.stream
        yield from self.stream

    async def owner_host_key(self):
        return OWNER_HOST_KEY

    async def unmount_root(self):
        self.log.append("unmount_root")

    async def request(self, app, method, path, body=None, token="default"):
        token = self.token if token == "default" else token
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="https://stage0"
        ) as client:
            return await client.request(method, path, content=body, headers=headers)

    async def post(self, path, message, token="default"):
        body = raw(message) if isinstance(message, dict) else message
        return await self.request(self.owner_app, "POST", path, body, token)

    async def get(self, path, *, attest=False, token="default"):
        return await self.request(
            self.attest if attest else self.owner_app, "GET", path, None, token
        )

    async def status(self):
        return (await self.get("/owner-vm/v1/status", attest=True)).json()

    async def log_document(self):
        return (await self.get("/owner-vm/v1/event-log", attest=True)).json()

    async def claim(self, **kwargs):
        message = self.owner.claim(**kwargs)
        return message, await self.post("/owner-vm/v1/claim", message)

    async def keys(self, claim_message, **kwargs):
        response = await self.post(
            "/owner-vm/v1/keys", self.owner.keys(claim_message, **kwargs)
        )
        if self.stage0.task is not None:
            await self.stage0.task
        return response

    async def commit(self, rescue=False, digest=None):
        digest = digest or self.stage0.result_sha256
        path = "/owner-vm/v1/rescue-commit" if rescue else "/owner-vm/v1/commit"
        response = await self.post(path, self.owner.commit(digest, rescue=rescue))
        if self.stage0.after is not None:
            await self.stage0.after
        return response


@pytest.fixture
def make(tmp_path, owner, issuer, runner):
    def build(**kwargs):
        return Harness(tmp_path, owner, issuer, runner, **kwargs)

    return build


def refused(response, code, status=409):
    assert response.status_code == status, response.text
    assert response.json() == {"refusal": code}


def image_source_sha256(block: dict) -> str:
    """The claim's source_sha256, written independently (the Chutes SDK's rule): sha256 of the client's
    canonical JSON of the image source without its URL and its key."""
    digested = {k: v for k, v in block.items() if k not in ("url", "image_key")}
    return hashlib.sha256(
        json.dumps(
            digested, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def ownership_body(owner, claim_message):
    return {
        "vm_id": VM_ID,
        "stage0_release": RELEASE,
        "claim_key_set_sha256": owner.key_set_sha256,
        "claim_key_spki_sha256": owner.spki_sha256,
        "boot_id": BOOT_ID,
        "stage0_spki_sha256": SPKI,
        "claim_sha256": hashlib.sha256(raw(claim_message)).hexdigest(),
        "source_sha256": claim_message["source_sha256"],
    }


# --- honest paths -----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_first_claim_from_the_seed_end_to_end(make, owner):
    h = make()
    assert (await h.status())["stage"] == "locked"
    assert (await h.log_document())["events"] == []
    volume = (await h.get("/owner-vm/v1/volume")).json()
    assert volume == {
        "state": "blank",
        "header_sha256": None,
        "header_bytes": None,
        "luks_uuid": None,
    }
    h.volume.ops.clear()

    claim_message, response = await h.claim()
    assert response.status_code == 200
    assert response.json() == {"stage": "claimed", "boot_id": BOOT_ID}
    # Exactly the ownership event, over the baseline, before any key or root.
    document = await h.log_document()
    (event,) = document["events"]
    assert event["label"] == protocol.OWNERSHIP_EVENT
    assert json.loads(base64.b64decode(event["body_b64"])) == ownership_body(
        owner, claim_message
    )
    assert h.register.value == events.replay(
        BASELINE, [bytes.fromhex(event["digest"])], "sha384"
    )
    assert h.volume.ops == [
        "inspect"
    ]  # nothing opened, formatted or mounted before the keys
    assert h.stage0.disk is None
    seen, format_ = [], h.volume.format

    async def format_disk(key, progress):
        seen.append(h.stage0.disk)
        for percent in (1, 10, 11):
            progress(percent)
        seen.append(h.stage0.phase)
        await format_(key)

    h.volume.format = format_disk

    response = await h.keys(claim_message)
    assert response.status_code == 200
    status = await h.status()
    assert status["stage"] == "ready_for_commit"
    # The validator hears both states of the disk, the owner's client every tenth percent.
    assert seen == [
        "preparing",
        "formatting the volume (integrity tags over the whole disk): 10 %",
    ]
    assert h.stage0.disk == "ready"
    assert len(h.register.extended) == 1  # keys never extend
    # The open-to-record order: format, open on the copy, owner-root, the record (1) before the seed
    # is copied.
    assert h.volume.ops[:9] == [
        "inspect",
        "format",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "write_record:1",
        "copy_seed",
        "fsck -f -p",
    ]
    assert "grow_and_rename" in h.volume.ops
    assert bytes(h.volume.written) == b"seed-bytes"
    assert "integrate" in h.log

    result = (await h.get("/owner-vm/v1/result")).json()
    assert set(result) == protocol.RESULT_KEYS
    assert (result["generation_read"], result["generation_written"]) == (0, 1)
    assert result["ssh_host_keys"] == [OWNER_HOST_KEY]
    assert result["image_plaintext_sha256"] is None
    assert (
        result["rescue_host_key"] is None
        and result["fs_check"] is None
        and result["fs_counters_ok"] is True
    )
    assert result["wireguard"] == {
        "server_public_key": SERVER_PUBLIC,
        "listen_port": 51820,
        "overlay_server_ip": "10.66.0.1",
        "peers": [{"public_key": owner.wireguard_public, "address": "10.66.0.2/32"}],
    }
    digest = hashlib.sha256(raw(result)).hexdigest()
    assert digest == h.stage0.result_sha256

    response = await h.commit()
    assert response.json() == {"stage": "handing_over"}
    ready = [entry for name, entry in h.backend.calls if name == "ready"]
    assert ready == [
        {
            "name": "os",
            "mounted": True,
            "luks_uuid": "0f1e2d3c-4b5a-4968-8776-655443322110",
            "luks_header_sha256": "aa" * 32,
            "luks_header_bytes": 16 * 1024 * 1024,
            "luks_integrity": "hmac-sha256",
            "disk_generation": 0,
            "generation": 1,
        }
    ]
    labels = [e["label"] for e in (await h.log_document())["events"]]
    assert labels == [protocol.OWNERSHIP_EVENT, protocol.HANDOVER_EVENT]
    handover_body = json.loads(
        base64.b64decode((await h.log_document())["events"][1]["body_b64"])
    )
    assert handover_body == {
        "vm_id": VM_ID,
        "boot_id": BOOT_ID,
        "result_sha256": digest,
    }
    assert h.log[-1] == "finish"  # after the event: drop secrets, table, soft-reboot
    # The result stays readable for a client whose commit response was lost.
    assert (await h.get("/owner-vm/v1/result")).json() == result


@pytest.mark.asyncio
async def test_an_unlock_reads_the_record_checks_and_writes_g_plus_one(make, owner):
    h = make(
        volume=FakeVolume("luks2", key=owner.volume_key, record_=a_record(3, (100, 7)))
    )
    claim_message, response = await h.claim(mode="unlock", header="aa" * 32)
    assert response.status_code == 200
    await h.keys(claim_message, source=None, floor=3)
    assert (await h.status())["stage"] == "ready_for_commit"
    ops = h.volume.ops
    assert ops.index("counters") < ops.index("fsck -p") < ops.index("write_record:4")
    assert h.volume.record.generation == 4
    assert h.volume.record.counters == rec.Counters(
        120, 8
    )  # the counters after e2fsck -p
    result = (await h.get("/owner-vm/v1/result")).json()
    assert (result["generation_read"], result["generation_written"]) == (3, 4)
    assert result["ssh_host_keys"][0].startswith(
        "ssh-ed25519 "
    )  # read (or kept) from the owner root
    assert (
        "prepare_root",
        "/dev/mapper/owner-root",
        {"root": [owner.ssh_line]},
    ) in h.log
    assert h.backend.netplans == 1
    await h.commit()
    assert [
        entry["disk_generation"] for name, entry in h.backend.calls if name == "ready"
    ] == [3]


def next_boot(h, owner, issuer, runner, tmp_path, volume, name):
    """The same VM after a restart: a new boot of stage 0 over the same owner volume."""
    return Harness(tmp_path / name, owner, issuer, runner, volume=volume)


@pytest.mark.asyncio
async def test_a_resumed_first_claim_restarts_on_this_vms_generation_one(
    make, owner, issuer, runner, tmp_path
):
    """A resumed first claim restarts the owner's own interrupted first claim. The record
    stays at generation 1 until a first claim completes, so a second (or any later) interruption is
    resumed alike; a first claim always reads 0 and writes 1."""
    volume = FakeVolume("luks2", key=owner.volume_key, record_=a_record(1))
    volume.fsck_codes["-f -p"] = (
        8  # the copy is interrupted: the boot ends after record 1
    )
    h = make(volume=volume)
    claim_message, response = await h.claim(resume=True)
    assert response.status_code == 200
    await h.keys(claim_message)
    assert (await h.status())["refusal"] == "image_incompatible"
    assert volume.record.generation == 1
    assert volume.ops[:6] == [
        "inspect",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "write_record:1",
    ]
    assert "format" not in volume.ops

    volume.fsck_codes["-f -p"] = 0
    for name in ("boot-2", "boot-3"):
        again = next_boot(h, owner, issuer, runner, tmp_path, volume, name)
        volume.ops.clear()
        claim_message, response = await again.claim(resume=True)
        assert response.status_code == 200
        # Its own ownership event: the log is exactly [own] for this boot's claim.
        assert len((await again.log_document())["events"]) == 1
        await again.keys(claim_message)
        result = (await again.get("/owner-vm/v1/result")).json()
        assert (result["generation_read"], result["generation_written"]) == (0, 1)
        assert volume.record.generation == 1
        assert "format" not in volume.ops and "copy_seed" in volume.ops
        await again.commit()
        assert [
            (entry["disk_generation"], entry["generation"])
            for call, entry in again.backend.calls
            if call == "ready"
        ] == [(0, 1)]


@pytest.mark.asyncio
async def test_a_resumed_first_claim_without_a_record_restarts_from_the_format(
    make, owner
):
    """No record under the owner's key (a record region of zeros: the format's tag wipe had passed
    it): the first claim restarts from the format."""
    volume = FakeVolume("luks2", key=owner.volume_key, record_=None)
    h = make(volume=volume)
    claim_message, _ = await h.claim(resume=True)
    await h.keys(claim_message)
    assert (await h.status())["stage"] == "ready_for_commit"
    ops = volume.ops
    assert ops[:12] == [
        "inspect",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "close",
        "format",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "write_record:1",
    ]
    result = (await h.get("/owner-vm/v1/result")).json()
    assert (result["generation_read"], result["generation_written"]) == (0, 1)


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.EIO, "EIO"),
        OSError(errno.EILSEQ, "an integrity tag failed"),
        OSError(errno.ELOOP, "O_NOFOLLOW on udev's symlink"),
        vol.MappingMismatch("not the kernel's owner-os mapping"),
    ],
    ids=["EIO", "EILSEQ", "ELOOP", "mapping_mismatch"],
)
@pytest.mark.asyncio
async def test_a_resumed_first_claim_refuses_an_unreadable_record_and_formats_nothing(
    make, owner, error
):
    """A record region stage 0 cannot read is not "no record". The resumed first claim refuses
    ``volume_initialised`` and formats nothing, whatever the OSError.
    """
    volume = FakeVolume("luks2", key=owner.volume_key, record_=error)
    h = make(volume=volume)
    claim_message, _ = await h.claim(resume=True)
    await h.keys(claim_message)
    status = await h.status()
    assert (status["stage"], status["refusal"]) == ("refused", "volume_initialised")
    assert volume.ops == [
        "inspect",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "close",
    ]
    refused(await h.get("/owner-vm/v1/result"), "result_not_ready")


@pytest.mark.parametrize(
    "error, code",
    [
        (OSError(errno.ELOOP, "O_NOFOLLOW on udev's symlink"), "luks_policy"),
        (OSError(errno.EIO, "EIO"), "luks_policy"),
        (vol.MappingMismatch("not the kernel's owner-os mapping"), "luks_policy"),
        (rec.RecordInvalid("x"), "volume_foreign"),
    ],
    ids=["ELOOP", "EIO", "mapping_mismatch", "record_invalid"],
)
@pytest.mark.asyncio
async def test_an_unreadable_record_after_the_format_is_not_volume_foreign(
    make, owner, error, code
):
    """The format succeeds and the read-back of the fresh record fails. A read that fails is ``luks_policy`` (the fresh volume is not the policy's), never
    ``volume_foreign``; nothing is written."""
    volume = FakeVolume("blank")
    formatted = volume.format

    async def format_then_unreadable(key, _progress):
        await formatted(key)
        volume.record = error

    volume.format = format_then_unreadable
    h = make(volume=volume)
    claim_message, _ = await h.claim()
    await h.keys(claim_message)
    status = await h.status()
    assert (status["stage"], status["refusal"]) == ("refused", code)
    assert volume.ops == [
        "inspect",
        "format",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "close",
    ]


@pytest.mark.parametrize(
    "volume_kwargs, code",
    [
        ({"record_": a_record(2)}, "volume_initialised"),
        (
            {"record_": a_record(1, vm_id="22222222-2222-4222-8222-222222222222")},
            "volume_initialised",
        ),
        ({"record_": rec.RecordInvalid("x")}, "volume_initialised"),
        ({"record_": a_record(1), "key": b"\x01" * 32}, "key_rejected"),
    ],
)
@pytest.mark.asyncio
async def test_a_resumed_first_claim_never_formats_anything_but_its_own(
    make, owner, volume_kwargs, code
):
    volume_kwargs.setdefault("key", owner.volume_key)
    volume = FakeVolume("luks2", **volume_kwargs)
    h = make(volume=volume)
    claim_message, _ = await h.claim(resume=True)
    await h.keys(claim_message)
    assert (await h.status())["refusal"] == code
    assert "format" not in volume.ops and not any(
        op.startswith("write_record") for op in volume.ops
    )
    assert volume.ops[-1] == "close"


# --- rescue -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("fsck_code, fs_check", [(0, "clean"), (4, "needs_repair")])
@pytest.mark.asyncio
async def test_rescue_prepares_the_result_first_then_seals_extends_and_starts(
    make, owner, fsck_code, fs_check
):
    volume = FakeVolume("luks2", key=owner.volume_key, record_=a_record(5, (500, 9)))
    volume.fsck_codes["-n"] = fsck_code
    h = make(volume=volume)
    claim_message, _ = await h.claim(mode="unlock", header="aa" * 32, rescue=True)
    await h.keys(claim_message, source=None, floor=5)
    # The populate step in rescue: record G+1 first, then the read-only check; nothing mounted, no rescue action.
    ops = h.volume.ops
    assert ops.index("write_record:6") < ops.index("fsck -n")
    assert "fsck -p" not in ops
    assert not any(
        isinstance(item, tuple) and item[0] == "prepare_root" for item in h.log
    )
    assert "rescue_host_key" in h.log
    assert not any(
        isinstance(item, tuple) and item[0] == "rescue_start" for item in h.log
    )
    result = (await h.get("/owner-vm/v1/result")).json()
    assert result["rescue_host_key"] == RESCUE_HOST_KEY
    assert result["fs_check"] == fs_check
    assert result["ssh_host_keys"] == [OWNER_HOST_KEY]
    assert (
        len((await h.log_document())["events"]) == 1
    )  # the rescue event comes after the commit

    # A normal commit for a rescue claim is refused; the rescue-commit is accepted.
    refused(await h.commit(rescue=False), "commit_mismatch")
    response = await h.commit(rescue=True)
    assert response.json() == {"stage": "rescue"}
    assert [name for name, _ in h.backend.calls] == ["seal"]
    labels = [e["label"] for e in (await h.log_document())["events"]]
    assert labels == [protocol.OWNERSHIP_EVENT, protocol.RESCUE_EVENT]
    order = [item if isinstance(item, str) else item[0] for item in h.log]
    assert order[-3:] == ["drop_secrets", "rescue_access", "rescue_start"]
    assert (
        "rescue_start",
        fs_check == "clean",
    ) in h.log  # mounted only when e2fsck -n found it clean


@pytest.mark.asyncio
async def test_rescue_reports_counter_regression_instead_of_refusing(make, owner):
    volume = FakeVolume("luks2", key=owner.volume_key, record_=a_record(5, (900, 99)))
    h = make(volume=volume)
    claim_message, _ = await h.claim(mode="unlock", header="aa" * 32, rescue=True)
    await h.keys(claim_message, source=None, floor=5)
    result = (await h.get("/owner-vm/v1/result")).json()
    assert result["fs_counters_ok"] is False
    # The floor still applies in rescue.
    h2 = make(volume=FakeVolume("luks2", key=owner.volume_key, record_=a_record(4)))
    h2.stage0.claimed_marker = h2.stage0.claimed_marker.with_name("claimed-2")
    claim_message, _ = await h2.claim(mode="unlock", header="aa" * 32, rescue=True)
    await h2.keys(claim_message, source=None, floor=5)
    assert (await h2.status())["refusal"] == "generation_stale"


@pytest.mark.asyncio
async def test_rescue_reports_an_unreadable_superblock_instead_of_refusing(make, owner):
    """Rescue exists for a damaged superblock: the counters are reported (fs_counters_ok
    false, fs_check needs_repair), the record still moves to G+1 (the last readable counters) and the
    result is prepared; an unlock refuses owner_fs_needs_repair (use rescue)."""

    async def unreadable():
        volume.ops.append("counters")
        raise rec.RecordInvalid("owner-root has no readable ext4 superblock")

    volume = FakeVolume("luks2", key=owner.volume_key, record_=a_record(5, (500, 9)))
    volume.counters = unreadable
    h = make(volume=volume)
    claim_message, _ = await h.claim(mode="unlock", header="aa" * 32, rescue=True)
    await h.keys(claim_message, source=None, floor=5)
    assert (await h.status())["stage"] == "ready_for_commit"
    result = (await h.get("/owner-vm/v1/result")).json()
    assert (result["fs_counters_ok"], result["fs_check"]) == (False, "needs_repair")
    assert (result["generation_read"], result["generation_written"]) == (5, 6)
    assert volume.record.generation == 6
    assert volume.record.counters == rec.Counters(500, 9)
    assert not any(op.startswith("fsck") for op in volume.ops)
    await h.commit(rescue=True)
    assert ("rescue_start", False) in h.log  # needs_repair: owner-root stays unmounted

    volume = FakeVolume("luks2", key=owner.volume_key, record_=a_record(5, (500, 9)))
    volume.counters = unreadable
    h2 = make(volume=volume)
    h2.stage0.claimed_marker = h2.stage0.claimed_marker.with_name("claimed-2")
    claim_message, _ = await h2.claim(mode="unlock", header="aa" * 32)
    await h2.keys(claim_message, source=None, floor=5)
    assert (await h2.status())["refusal"] == "owner_fs_needs_repair"


# --- recovery ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("rescue", [False, True])
@pytest.mark.asyncio
async def test_a_recovery_is_an_unlock_of_the_header_the_owners_key_opens(
    make, owner, rescue
):
    """A client restored from a pre-claim backup recovers in the same boot: under the ownership event
    and in the claiming session, the volume key opens the header the client observed; the unlock (or
    rescue) runs as usual with the backup's floor, and the result also names the generation record and
    the launch generation so the client re-pins before its commit."""
    volume = FakeVolume("luks2", key=owner.volume_key, record_=a_record(7, (100, 7)))
    h = make(volume=volume)
    observed = (await h.get("/owner-vm/v1/volume")).json()
    claim_message, response = await h.claim(
        mode="recover", header=observed["header_sha256"], rescue=rescue
    )
    assert response.status_code == 200
    (event,) = (await h.log_document())["events"]
    assert json.loads(base64.b64decode(event["body_b64"])) == ownership_body(
        owner, claim_message
    )
    await h.keys(claim_message, source=None, floor=0)
    assert (await h.status())["stage"] == "ready_for_commit"
    result = (await h.get("/owner-vm/v1/result")).json()
    assert set(result) == protocol.RECOVERY_RESULT_KEYS
    assert set(result) - protocol.RESULT_KEYS == {
        "generation_record",
        "launch_generation",
    }
    assert result["schema"] == protocol.RESULT_SCHEMA
    assert (result["generation_read"], result["generation_written"]) == (7, 8)
    assert (result["luks_uuid"], result["header_sha256"], result["header_bytes"]) == (
        "0f1e2d3c-4b5a-4968-8776-655443322110",
        observed["header_sha256"],
        16 * 1024 * 1024,
    )
    assert result["generation_record"] == {
        "vm_id": VM_ID,
        "generation": 7,
        "stage0_release": RELEASE,
        "written_at": 1,
        "ext4_kbytes_written": 100,
        "jbd2_sequence": 7,
    }
    assert result["launch_generation"] == 4
    assert hashlib.sha256(raw(result)).hexdigest() == h.stage0.result_sha256
    assert volume.record.generation == 8
    assert (result["rescue_host_key"] is not None) is rescue
    response = await h.commit(rescue=rescue)
    assert response.json() == {"stage": "rescue" if rescue else "handing_over"}
    labels = [e["label"] for e in (await h.log_document())["events"]]
    assert labels == [
        protocol.OWNERSHIP_EVENT,
        protocol.RESCUE_EVENT if rescue else protocol.HANDOVER_EVENT,
    ]


@pytest.mark.asyncio
async def test_a_normal_unlock_result_is_unchanged_and_gcp_has_no_launch_generation(
    make, owner
):
    h = make(volume=FakeVolume("luks2", key=owner.volume_key, record_=a_record(3)))
    claim_message, _ = await h.claim(mode="unlock", header="aa" * 32)
    await h.keys(claim_message, source=None, floor=3)
    assert set((await h.get("/owner-vm/v1/result")).json()) == protocol.RESULT_KEYS
    gcp = make(
        volume=FakeVolume("luks2", key=owner.volume_key, record_=a_record(3)), gcp=True
    )
    gcp.stage0.claimed_marker = gcp.stage0.claimed_marker.with_name("claimed-gcp")
    claim_message, _ = await gcp.claim(mode="recover", header="aa" * 32)
    await gcp.keys(claim_message, source=None, floor=0)
    result = (await gcp.get("/owner-vm/v1/result")).json()
    assert result["launch_generation"] is None
    assert result["generation_record"]["generation"] == 3


@pytest.mark.parametrize(
    "volume_kwargs, floor, code",
    [
        ({"key": b"\x01" * 32}, 0, "key_rejected"),
        (
            {"record_": a_record(7, vm_id="22222222-2222-4222-8222-222222222222")},
            0,
            "volume_foreign",
        ),
        ({"record_": rec.RecordInvalid("x")}, 0, "volume_foreign"),
        ({"record_": None}, 0, "volume_foreign"),
        ({"record_": a_record(7)}, 8, "generation_stale"),
    ],
)
@pytest.mark.asyncio
async def test_a_recovery_refuses_a_wrong_key_or_another_volume(
    make, owner, volume_kwargs, floor, code
):
    volume_kwargs.setdefault("key", owner.volume_key)
    volume_kwargs.setdefault("record_", a_record(7))
    volume = FakeVolume("luks2", **volume_kwargs)
    h = make(volume=volume)
    claim_message, _ = await h.claim(mode="recover", header="aa" * 32)
    await h.keys(claim_message, source=None, floor=floor)
    status = await h.status()
    assert (status["stage"], status["refusal"]) == ("refused", code)
    refused(await h.get("/owner-vm/v1/result"), "result_not_ready")
    assert volume.ops[-1] == "close"
    assert not any(op.startswith(("write_record", "fsck")) for op in volume.ops)
    if code == "key_rejected":
        # nothing about the volume beyond its (public) header
        assert "read_record" not in volume.ops and "map_root" not in volume.ops


@pytest.mark.parametrize(
    "state, kwargs, code",
    [
        ("blank", {"header": "aa" * 32}, "volume_blank"),
        ("luks2", {"header": "bb" * 32}, "header_mismatch"),
        ("other", {"header": "aa" * 32}, "luks_policy"),
        ("luks2", {"header": None}, "claim_signature_invalid"),
        ("luks2", {"header": "aa" * 32, "resume": True}, "claim_signature_invalid"),
    ],
)
@pytest.mark.asyncio
async def test_a_recovery_claim_and_its_volume_check_refusals(make, owner, state, kwargs, code):
    h = make(volume=FakeVolume(state, key=owner.volume_key))
    _, response = await h.claim(mode="recover", **kwargs)
    refused(response, code)
    assert h.register.extended == []


# --- claim-once, claim-check, volume-check and ownership-event refusals -------------------------


@pytest.mark.asyncio
async def test_claim_token_refusals_are_401(make, issuer, owner):
    h = make()
    message = owner.claim()
    refused(
        await h.post("/owner-vm/v1/claim", message, token=None),
        "claim_token_invalid",
        401,
    )
    for token in (
        issuer.token(aud="vm-other", key_set_sha256=owner.key_set_sha256),
        issuer.token(
            vm_id="00000000-0000-4000-8000-000000000000",
            key_set_sha256=owner.key_set_sha256,
        ),
        issuer.token(key_set_sha256="cd" * 32),
    ):
        refused(
            await h.post("/owner-vm/v1/claim", message, token=token),
            "claim_token_invalid",
            401,
        )
    for path in ("/owner-vm/v1/volume", "/owner-vm/v1/progress", "/owner-vm/v1/result"):
        refused(await h.get(path, token=None), "claim_token_invalid", 401)
    refused(
        await h.get("/vm/identity", attest=True, token=None), "claim_token_invalid", 401
    )
    assert (await h.get("/vm/identity", attest=True)).json()["vm_id"] == VM_ID
    assert h.register.extended == []
    assert h.stage0.pre_ownership_event_refusals == 0  # unauthenticated noise spends no attempt


@pytest.mark.asyncio
async def test_claim_once_one_claim_per_boot(make):
    h = make()
    _, response = await h.claim()
    assert response.status_code == 200
    _, response = await h.claim()
    refused(response, "claim_already_made")
    assert len(h.register.extended) == 1


@pytest.mark.asyncio
async def test_claim_check_refusals(make, owner):
    from cryptography.hazmat.primitives.asymmetric import ed25519

    h = make()
    other = ed25519.Ed25519PrivateKey.generate()
    _, response = await h.claim(key=other)
    refused(response, "claim_signature_invalid")
    _, response = await h.claim(spki="ef" * 32)
    refused(response, "claim_other_boot")
    # Answered with its own code, never reported on the heartbeat (not a Chutes validator refusal code).
    assert (await h.status())["refusal"] == "claim_other_boot"
    assert h.stage0.latest_refusal() is None
    _, response = await h.claim(vm_id="11111111-1111-4111-8111-111111111111")
    refused(response, "vm_id_mismatch")
    extra = sorted([owner.spki_sha256, "00" * 32])
    _, response = await h.claim(key_set=extra)
    refused(response, "claim_key_unexpected")
    assert h.register.extended == []
    assert (await h.status())["refusal"] == "claim_key_unexpected"
    assert (await h.status())["stage"] == "locked"


@pytest.mark.asyncio
async def test_five_refusals_before_the_ownership_event_end_the_boot(make, owner):
    h = make()
    for _ in range(5):
        _, response = await h.claim(spki="ef" * 32)
        refused(response, "claim_other_boot")
    assert (await h.status())["stage"] == "refused"
    _, response = await h.claim()
    assert response.status_code == 409
    assert h.register.extended == []


@pytest.mark.parametrize(
    "state, kwargs, code",
    [
        ("luks2", {}, "volume_initialised"),
        ("other", {}, "volume_initialised"),
        ("other", {"resume": True}, "volume_initialised"),
        ("blank", {"mode": "unlock", "header": "aa" * 32}, "volume_blank"),
        ("other", {"mode": "unlock", "header": "aa" * 32}, "luks_policy"),
        ("luks2", {"mode": "unlock", "header": "bb" * 32}, "header_mismatch"),
    ],
)
@pytest.mark.asyncio
async def test_volume_check_refusals(make, state, kwargs, code):
    h = make(volume=FakeVolume(state))
    _, response = await h.claim(**kwargs)
    refused(response, code)
    assert h.register.extended == []
    assert h.volume.ops == ["inspect"]


@pytest.mark.asyncio
async def test_ownership_event_register_not_at_baseline(make):
    h = make()
    h.register.value = b"\x01" * 48  # extended since the boot-time baseline
    _, response = await h.claim()
    refused(response, "register_not_baseline")
    assert h.register.extended == []


@pytest.mark.asyncio
async def test_ownership_event_failed_extension_ends_the_boot(make):
    h = make()
    h.register.fail = True
    _, response = await h.claim()
    refused(response, "register_not_baseline")
    assert (await h.status())["stage"] == "refused"


@pytest.mark.asyncio
async def test_a_restart_after_the_ownership_event_never_takes_a_second_claim(
    make, owner, issuer, runner, tmp_path
):
    h = make()
    await h.claim()
    restarted = Harness(tmp_path / "again", owner, issuer, runner)
    restarted.stage0.claimed_marker = h.stage0.claimed_marker
    restarted.stage0.__init__(
        release=RELEASE,
        backend=restarted.backend,
        event_log=events.EventLog(FakeRegister(), BASELINE),
        owner_volume=FakeVolume(),
        spki_sha256=SPKI,
        boot_id=BOOT_ID,
        token_keys=issuer.keys,
        seed_path=str(restarted.seed),
        run_command=runner,
        nextroot=restarted.nextroot,
        claimed_marker=h.stage0.claimed_marker,
        hooks=restarted.stage0.hooks,
    )
    assert (await restarted.status())["stage"] == "refused"
    _, response = await restarted.claim()
    refused(response, "claim_already_made")


@pytest.mark.asyncio
async def test_a_host_data_mismatch_refuses_every_claim(make):
    h = make(start_refusal="host_data_mismatch")
    status = await h.status()
    assert (status["stage"], status["refusal"]) == ("refused", "host_data_mismatch")
    _, response = await h.claim()
    refused(response, "host_data_mismatch")


# --- keys refusals ------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_keys_refusals(make, owner):
    from cryptography.hazmat.primitives.asymmetric import ed25519

    h = make()
    claim_message = owner.claim()
    refused(
        await h.post("/owner-vm/v1/keys", owner.keys(claim_message)),
        "claim_key_mismatch",
    )  # before a claim
    claim_message, _ = await h.claim()
    refused(
        await h.post(
            "/owner-vm/v1/keys",
            owner.keys(claim_message, key=ed25519.Ed25519PrivateKey.generate()),
        ),
        "claim_key_mismatch",
    )
    refused(
        await h.post("/owner-vm/v1/keys", owner.keys(claim_message, boot_id="other")),
        "claim_key_mismatch",
    )
    assert (await h.status())[
        "stage"
    ] == "claimed"  # refused unread; the claiming session may still send
    assert h.volume.ops == ["inspect"]
    await h.keys(claim_message)
    refused(
        await h.post("/owner-vm/v1/keys", owner.keys(claim_message)),
        "claim_key_mismatch",
    )  # once only


@pytest.mark.parametrize(
    "volume_kwargs, keys_kwargs, code",
    [
        ({"key": b"\x01" * 32, "record_": a_record(3)}, {"floor": 3}, "key_rejected"),
        (
            {"record_": a_record(3, vm_id="22222222-2222-4222-8222-222222222222")},
            {"floor": 3},
            "volume_foreign",
        ),
        ({"record_": None}, {"floor": 0}, "volume_foreign"),
        ({"record_": rec.RecordInvalid("x")}, {"floor": 0}, "volume_foreign"),
        ({"record_": a_record(2)}, {"floor": 3}, "generation_stale"),
        ({"record_": a_record(3, (999, 7))}, {"floor": 3}, "fs_counter_regressed"),
    ],
)
@pytest.mark.asyncio
async def test_unlock_refusals_close_the_volume_and_zero_the_key(
    make, owner, monkeypatch, volume_kwargs, keys_kwargs, code
):
    zeroed = []
    real_zero = protocol.Keys.zero
    monkeypatch.setattr(
        protocol.Keys, "zero", lambda self: (zeroed.append(True), real_zero(self))
    )
    volume_kwargs.setdefault("key", owner.volume_key)
    h = make(volume=FakeVolume("luks2", **volume_kwargs))
    claim_message, _ = await h.claim(mode="unlock", header="aa" * 32)
    await h.keys(claim_message, source=None, **keys_kwargs)
    status = await h.status()
    assert (status["stage"], status["refusal"]) == ("refused", code)
    assert zeroed == [True]
    assert h.volume.ops[-1] == "close"
    assert h.stage0.result is None
    refused(await h.get("/owner-vm/v1/result"), "result_not_ready")
    assert h.stage0.latest_refusal() == code


@pytest.mark.asyncio
async def test_a_needs_repair_unlock_points_at_rescue(make, owner):
    volume = FakeVolume("luks2", key=owner.volume_key, record_=a_record(3))
    volume.fsck_codes["-p"] = 4
    h = make(volume=volume)
    claim_message, _ = await h.claim(mode="unlock", header="aa" * 32)
    await h.keys(claim_message, source=None, floor=3)
    assert (await h.status())["refusal"] == "owner_fs_needs_repair"


@pytest.mark.asyncio
async def test_a_header_swapped_after_the_volume_check_is_refused(make, owner):
    volume = FakeVolume("luks2", key=owner.volume_key, record_=a_record(3))
    volume.swap_header_at_keys = True
    h = make(volume=volume)
    claim_message, _ = await h.claim(mode="unlock", header="aa" * 32)
    await h.keys(claim_message, source=None, floor=3)
    assert (await h.status())["refusal"] == "header_mismatch"
    assert "open" not in volume.ops


@pytest.mark.asyncio
async def test_an_image_first_claim_and_its_refusals(make, owner):
    from .test_ovm_image import encode

    plaintext = b"\x00" * 1024 + (0xEF53).to_bytes(2, "little")
    stream, source = encode(plaintext, bytes(32))
    image_block = {
        "type": "image",
        "url": "https://store.example/i",
        "ciphertext_sha256": source.ciphertext_sha256,
        "plaintext_sha256": source.plaintext_sha256,
        "plaintext_bytes": source.plaintext_bytes,
        "header_sha256": source.header_sha256,
        "image_key": protocol.b64(bytes(32)),
    }
    digest = image_source_sha256(image_block)
    h = make()
    h.stream = [stream]
    claim_message, _ = await h.claim(source_sha256=digest)
    await h.keys(claim_message, source=image_block)
    result = (await h.get("/owner-vm/v1/result")).json()
    assert result["image_plaintext_sha256"] == source.plaintext_sha256
    assert bytes(h.volume.written) == plaintext
    assert ("fetch", "https://store.example/i") in h.log

    for stream_value, code in (
        ([stream[:-3]], "image_truncated"),
        (Refusal("image_fetch_failed"), "image_fetch_failed"),
        ([stream + b"x"], "image_trailing_data"),
    ):
        h = make()
        h.stage0.claimed_marker = h.stage0.claimed_marker.with_name(f"claimed-{code}")
        h.stream = stream_value
        claim_message, _ = await h.claim(source_sha256=digest)
        await h.keys(claim_message, source=image_block)
        assert (await h.status())["refusal"] == code


@pytest.mark.asyncio
async def test_an_incompatible_root_is_refused_after_the_copy(make, owner):
    h = make()

    async def incompatible(root, run):
        raise Refusal("image_incompatible")

    h.stage0.hooks.integrate = incompatible
    claim_message, _ = await h.claim()
    await h.keys(claim_message)
    assert (await h.status())["refusal"] == "image_incompatible"
    assert "unmount_root" in h.log and h.volume.ops[-1] == "close"


# --- commit and rescue-commit -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_commit_refusals_and_idempotence(make, owner):
    h = make()
    claim_message, _ = await h.claim()
    refused(
        await h.post("/owner-vm/v1/commit", owner.commit("00" * 32)), "commit_mismatch"
    )  # no result yet
    refused(await h.get("/owner-vm/v1/result"), "result_not_ready")
    await h.keys(claim_message)
    refused(await h.commit(digest="00" * 32), "commit_mismatch")
    refused(await h.commit(rescue=True), "commit_mismatch")
    assert len(h.register.extended) == 1
    assert (await h.commit()).json() == {"stage": "handing_over"}
    assert (await h.commit()).json() == {
        "stage": "handing_over"
    }  # a lost response: resent, no effect
    assert len(h.register.extended) == 2
    assert [name for name, _ in h.backend.calls] == ["ready"]
    assert h.log.count("finish") == 1


@pytest.mark.asyncio
async def test_a_ready_the_validator_does_not_take_is_retried_without_an_event(make, owner):
    h = make()
    claim_message, _ = await h.claim()
    await h.keys(claim_message)
    h.backend.fail_ready = True
    response = await h.commit()
    assert response.status_code == 503
    assert "refusal" not in response.json()  # transient: the client retries the commit
    assert (await h.status())["stage"] == "ready_for_commit"
    assert len(h.register.extended) == 1 and "finish" not in h.log
    h.backend.fail_ready = False
    assert (await h.commit()).json() == {"stage": "handing_over"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_code, refusal",
    [
        ("vm_policy_not_installed", "launch_refused"),
        ("vm_mount_generation_stale", "generation_stale"),
    ],
)
async def test_a_final_ready_refusal_ends_the_retries_and_is_reported(
    make, owner, api_code, refusal
):
    """The Chutes validator's final 409 form ends the retries: the commit (and every later
    one) is refused with the mapped code, the status and the heartbeat report it, no handover event is
    extended and nothing hands over."""
    h = make()
    claim_message, _ = await h.claim()
    await h.keys(claim_message)
    h.backend.refuse_ready = api_code
    response = await h.commit()
    refused(response, refusal)
    status = await h.status()
    assert (status["stage"], status["refusal"]) == ("refused", refusal)
    assert h.stage0.latest_refusal() == refusal
    assert len(h.register.extended) == 1 and "finish" not in h.log
    h.backend.refuse_ready = None
    refused(await h.commit(), refusal)  # later commits too, without calling ready again
    assert [name for name, _ in h.backend.calls] == ["ready"]
    refused(await h.commit(rescue=True), refusal)


@pytest.mark.asyncio
async def test_a_final_seal_refusal_starts_no_rescue(make, owner):
    h = make(
        volume=FakeVolume("luks2", key=owner.volume_key, record_=a_record(5, (500, 9)))
    )
    claim_message, _ = await h.claim(mode="unlock", rescue=True, header="aa" * 32)
    await h.keys(claim_message, source=None, floor=5)
    assert (await h.status())["stage"] == "ready_for_commit"
    h.backend.refuse_ready = "vm_guest_authority_ended"
    refused(await h.commit(rescue=True), "launch_refused")
    assert len(h.register.extended) == 1
    assert "drop_secrets" not in h.log and not any(
        e[0] == "rescue_start" for e in h.log if isinstance(e, tuple)
    )


# --- GCP and bare-metal SEV-SNP -------------------------------------------------------------------------


class Pcr15(FakeRegister):
    name = "pcr15"
    algorithm = "sha256"
    size = 32

    def extend(self, digest):
        self.extended.append(bytes(digest))
        self.value = hashlib.sha256(self.value + bytes(digest)).digest()


@pytest.mark.asyncio
async def test_gcp_binds_the_token_vm_and_key_set_and_extends_pcr15(
    make, owner, issuer
):
    h = make(gcp=True, register=Pcr15(bytes(32)))
    claim_message, response = await h.claim()
    assert response.status_code == 200
    document = await h.log_document()
    assert (document["register"], document["algorithm"], document["baseline"]) == (
        "pcr15",
        "sha256",
        "00" * 32,
    )
    # Once claimed, the boot admits only a token naming this VM and key set.
    other = issuer.token(
        aud="7351234567890",
        vm_id="33333333-3333-4333-8333-333333333333",
        key_set_sha256=owner.key_set_sha256,
        kid=False,
    )
    refused(
        await h.get("/owner-vm/v1/progress", token=other), "claim_token_invalid", 401
    )
    assert (await h.get("/vm/identity", attest=True)).status_code == 404
    status = await h.status()
    assert status["launch_generation"] is None


@pytest.mark.asyncio
async def test_gcp_claim_key_set_must_equal_the_tokens(make, owner, issuer):
    h = make(gcp=True, register=Pcr15(bytes(32)))
    h.token = issuer.token(aud="7351234567890", key_set_sha256="cd" * 32, kid=False)
    _, response = await h.claim()
    refused(response, "claim_key_unexpected")


@pytest.mark.asyncio
async def test_bare_metal_snp_has_no_register_and_no_log_route(
    make, owner, tmp_path, issuer, runner
):
    h = make()
    h.stage0.event_log = events.EventLog(None, None)
    assert (await h.get("/owner-vm/v1/event-log", attest=True)).status_code == 404
    claim_message, response = await h.claim()
    assert response.status_code == 200
    _, response = await h.claim()
    refused(response, "claim_already_made")  # claim-once without a register
    assert (await h.status())["launch_generation"] == 4


@pytest.mark.asyncio
async def test_progress_and_the_owner_volume_answer(make, owner):
    h = make(volume=FakeVolume("luks2"))
    answer = (await h.get("/owner-vm/v1/volume")).json()
    assert answer == {
        "state": "luks2",
        "header_sha256": "aa" * 32,
        "header_bytes": 16 * 1024 * 1024,
        "luks_uuid": "0f1e2d3c-4b5a-4968-8776-655443322110",
    }
    assert (await h.get("/owner-vm/v1/progress")).json() == {
        "phase": "waiting for a claim"
    }
    h2 = make(volume=FakeVolume("other"))
    refused(await h2.get("/owner-vm/v1/volume"), "luks_policy")


@pytest.mark.asyncio
async def test_a_body_over_256_kib_is_refused_before_the_app(make):
    h = make()
    response = await h.post("/owner-vm/v1/claim", b"x" * (256 * 1024 + 1))
    assert response.status_code == 413
    assert h.stage0.pre_ownership_event_refusals == 0


def test_settings_are_closed(tmp_path):
    path = tmp_path / "stage0.json"
    settings = {
        "schema": "chutes-owner-vm/v1/stage0-settings",
        "backend": "gcp",
        "tee_type": "sev-snp",
        "release": RELEASE,
        "kernel_release": "7.0.0-30-generic",
        "claim_token_key_directory": "/etc/chutes-owner-vm/claim-token-keys",
        "seed_path": "/usr/share/chutes-owner-vm/seed.ext4",
        "managed_control_url": "",
        "api_ca_path": "",
        "launch_key_directory": "/x",
        "minimum_key_epoch": 1,
        "dns_server": "8.8.8.8",
        "data_volumes": {"feature": "data-volumes/v1", "max": 1},
    }
    path.write_text(json.dumps(settings))
    assert service.load_settings(path)["backend"] == "gcp"
    path.write_text(
        json.dumps(
            {**settings, "data_volumes": {"feature": "data-volumes/v1", "max": 0}}
        )
    )
    assert service.load_settings(path)["data_volumes"]["max"] == 0
    path.write_text(json.dumps({**settings, "tee_type": "tdx"}))
    assert service.load_settings(path)["tee_type"] == "tdx"  # GCP TDX (c3)
    for change in (
        {"backend": "aws"},
        {"tee_type": "sev"},
        {"extra": 1},
        # The role renders typed JSON; a per-key template would have written strings.
        {"minimum_key_epoch": "1"},
        {"minimum_key_epoch": 0},
        # No customer-image store CA (GCS signed URLs over public TLS).
        {"image_ca_path": None},
        {"image_ca_path": "/etc/chutes-owner-vm/image-ca.pem"},
        {"release": 3},
        # data-volumes/v1: exactly the feature and a max of 0 or 1, typed.
        {"data_volumes": None},
        {"data_volumes": {"feature": "data-volumes/v1"}},
        {"data_volumes": {"feature": "data-volumes/v2", "max": 1}},
        {"data_volumes": {"feature": "data-volumes/v1", "max": 2}},
        {"data_volumes": {"feature": "data-volumes/v1", "max": -1}},
        {"data_volumes": {"feature": "data-volumes/v1", "max": "1"}},
        {"data_volumes": {"feature": "data-volumes/v1", "max": True}},
        {"data_volumes": {"feature": "data-volumes/v1", "max": 1, "x": 0}},
    ):
        path.write_text(json.dumps({**settings, **change}))
        with pytest.raises(ValueError):
            service.load_settings(path)


def test_the_tdx_baseline_is_recorded_once_per_boot(tmp_path, monkeypatch):
    path = tmp_path / "rtmr3:sha384"
    path.write_bytes(BASELINE)
    monkeypatch.setattr(events, "RTMR3_PATH", path)

    class Register(events.TdxRtmr3):
        def __init__(self):
            super().__init__(path=path)

    monkeypatch.setattr(events, "TdxRtmr3", Register)
    baseline_file = tmp_path / "rtmr3-baseline"
    settings = {"backend": "bare-metal", "tee_type": "tdx"}
    log = service.make_event_log(settings, baseline_file=baseline_file)
    assert log.baseline == BASELINE and baseline_file.read_text() == BASELINE.hex()
    path.write_bytes(
        b"\x02" * 48
    )  # extended since: a restarted service keeps the boot's baseline
    again = service.make_event_log(settings, baseline_file=baseline_file)
    assert again.baseline == BASELINE and not again.at_baseline()
    assert (
        service.make_event_log(
            {"backend": "bare-metal", "tee_type": "sev-snp"}
        ).register
        is None
    )


@pytest.mark.asyncio
async def test_a_vtpm_quote_never_runs_beside_an_extension(make, monkeypatch):
    """GCP: the quoter quotes PCR15 and then reads it; the quote holds stage0.lock, under which every
    extension (ownership, handover, rescue) runs, so the two never interleave."""
    import chutes_guest_services.providers.base as providers

    h = make(gcp=True)
    seen = []

    async def quote(argv, timeout):
        seen.append((argv[0], h.stage0.lock.locked()))
        return 0, json.dumps({"quote": "q"}).encode(), b""

    monkeypatch.setattr(providers, "run_bounded_subprocess", quote)
    monkeypatch.setattr(providers, "usable_vtpm_quote", lambda document: document)
    monkeypatch.setattr(
        providers, "vtpm_qualifying_data", lambda nonce, spki: "ab" * 32
    )
    response = await h.get("/vtpm/quote?nonce=" + "a" * 64, attest=True, token=None)
    assert response.status_code == 200, response.text
    assert seen == [("/usr/local/bin/chutes-vtpm-quote", True)]


@pytest.mark.asyncio
async def test_a_public_vtpm_quote_never_resets_the_lockout(make, monkeypatch):
    """The unauthenticated /vtpm/quote route runs the quoter's quote mode only (``--nonce``), never
    ``--reset-lockout``, however often it is asked; only the GCP backend's start resets the lockout."""
    import chutes_guest_services.providers.base as providers

    h = make(gcp=True)
    seen = []

    async def quote(argv, timeout):
        seen.append(list(argv))
        return 0, json.dumps({"quote": "q"}).encode(), b""

    monkeypatch.setattr(providers, "run_bounded_subprocess", quote)
    monkeypatch.setattr(providers, "usable_vtpm_quote", lambda document: document)
    monkeypatch.setattr(
        providers, "vtpm_qualifying_data", lambda nonce, spki: "ab" * 32
    )
    for _ in range(3):
        response = await h.get("/vtpm/quote?nonce=" + "a" * 64, attest=True, token=None)
        assert response.status_code == 200, response.text
    assert seen == [["/usr/local/bin/chutes-vtpm-quote", "--nonce", "ab" * 32]] * 3


# --- the binding register and the quote routes by TEE -----------------------------------------------


def test_the_binding_register_is_chosen_by_tee_on_both_backends(tmp_path, monkeypatch):
    """TDX is RTMR3 on bare metal and on GCP (c3); GCP SEV-SNP is PCR15 over zero; bare-metal SEV-SNP has
    no register."""
    path = tmp_path / "rtmr3:sha384"
    path.write_bytes(BASELINE)

    class Register(events.TdxRtmr3):
        def __init__(self):
            super().__init__(path=path)

    monkeypatch.setattr(events, "TdxRtmr3", Register)
    for backend in ("gcp", "bare-metal"):
        log = service.make_event_log(
            {"backend": backend, "tee_type": "tdx"},
            baseline_file=tmp_path / f"{backend}-baseline",
        )
        assert isinstance(log.register, events.TdxRtmr3) and log.baseline == BASELINE
    snp = service.make_event_log({"backend": "gcp", "tee_type": "sev-snp"})
    assert isinstance(snp.register, events.VtpmPcr15) and snp.baseline == bytes(32)
    assert (
        service.make_event_log(
            {"backend": "bare-metal", "tee_type": "sev-snp"}
        ).register
        is None
    )


ROUTES = {
    "/tdx/quote": "tdx",
    "/snp/report": "sev-snp",
    "/snp/cert-chain": "sev-snp",
    "/vtpm/quote": "gcp-sev-snp",
}


@pytest.mark.parametrize(
    "gcp, tee_type, served",
    [
        (True, "tdx", {"/tdx/quote"}),
        (True, "sev-snp", {"/snp/report", "/snp/cert-chain", "/vtpm/quote"}),
        (False, "tdx", {"/tdx/quote"}),
        (False, "sev-snp", {"/snp/report", "/snp/cert-chain"}),
    ],
    ids=["gcp-tdx", "gcp-sev-snp", "bare-metal-tdx", "bare-metal-sev-snp"],
)
def test_the_quote_routes_are_the_tees_only(make, gcp, tee_type, served):
    """GCP TDX serves /tdx/quote only: no vTPM quote (the vTPM is outside the TD's TCB; RTMR3 is in the TD
    quote) and no SEV-SNP route; every other build serves only its own TEE's routes."""
    h = make(gcp=gcp, tee_type=tee_type)
    app = h.attest
    while not hasattr(app, "routes"):
        app = app.app  # the body-limit wrapper
    paths = {route.path for route in app.routes}
    assert {path for path in ROUTES if path in paths} == served
    assert {"/owner-vm/v1/event-log", "/owner-vm/v1/status", "/vm/identity"} <= paths


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/vtpm/quote", "/snp/report", "/snp/cert-chain"])
async def test_a_gcp_tdx_vm_answers_404_on_vtpm_and_snp_routes(make, path):
    h = make(gcp=True, tee_type="tdx")
    response = await h.get(f"{path}?nonce=" + "a" * 64, attest=True, token=None)
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_gcp_tdx_extends_the_ownership_event_into_rtmr3(make, owner, register):
    """GCP TDX: the token's aud is the AK's instance id (as on SEV-SNP), and the ownership event goes to
    RTMR3 (SHA-384) over the boot-time baseline, exactly as on bare-metal TDX."""
    h = make(gcp=True, tee_type="tdx", register=register)
    claim_message, response = await h.claim()
    assert response.status_code == 200, response.text
    document = await h.log_document()
    assert (document["register"], document["algorithm"], document["baseline"]) == (
        "rtmr3",
        "sha384",
        BASELINE.hex(),
    )
    (event,) = document["events"]
    assert event["label"] == protocol.OWNERSHIP_EVENT
    assert register.extended == [bytes.fromhex(event["digest"])]
    assert len(register.extended[0]) == 48
    assert (await h.status())["launch_generation"] is None


# --- the keys check: the keys message's source is the one the claim and the ownership event named ------


def _image(
    plaintext=b"\x00" * 1024 + (0xEF53).to_bytes(2, "little"), url="https://a.example/i"
):
    from .test_ovm_image import encode

    stream, source = encode(plaintext, bytes(32))
    block = {
        "type": "image",
        "url": url,
        "ciphertext_sha256": source.ciphertext_sha256,
        "plaintext_sha256": source.plaintext_sha256,
        "plaintext_bytes": source.plaintext_bytes,
        "header_sha256": source.header_sha256,
        "image_key": protocol.b64(bytes(32)),
    }
    return stream, block


@pytest.mark.asyncio
async def test_the_ownership_event_names_the_claims_image_before_any_key(make, owner):
    """The image a first claim will write is in the register with the ownership event, before the keys:
    a later quote proves which image the owner's claim named (and null for the seed)."""
    stream, block = _image()
    digest = image_source_sha256(block)
    h = make()
    h.stream = [stream]
    claim_message, response = await h.claim(source_sha256=digest)
    assert response.status_code == 200
    (event,) = (await h.log_document())["events"]
    body = json.loads(base64.b64decode(event["body_b64"]))
    assert body == ownership_body(owner, claim_message)
    assert body["source_sha256"] == digest
    assert h.register.extended == [
        events.event_digest(
            protocol.OWNERSHIP_EVENT, protocol.canonical(body), "sha384"
        )
    ]
    await h.keys(claim_message, source=block)
    assert (await h.get("/owner-vm/v1/result")).json()["image_plaintext_sha256"] == (
        block["plaintext_sha256"]
    )
    seed = make()
    seed.stage0.claimed_marker = seed.stage0.claimed_marker.with_name("claimed-seed")
    seed_claim, _ = await seed.claim()
    (event,) = (await seed.log_document())["events"]
    assert json.loads(base64.b64decode(event["body_b64"]))["source_sha256"] is None


@pytest.mark.asyncio
async def test_the_keys_check_refuses_a_source_the_claim_did_not_name_and_uses_no_key(
    make, owner
):
    """image_source_mismatch: another image than the claim named, an image after a seed claim, the seed
    after an image claim. The message is refused unread (nothing fetched, nothing written, the volume not
    opened) and the claiming session may still send the keys it claimed for."""
    stream, block = _image()
    _other_stream, other = _image(plaintext=b"\x01" * 2048)
    digest = image_source_sha256(block)
    cases = [
        (digest, other),  # another image
        (None, block),  # an image after a seed claim
        (digest, "seed"),  # the seed after an image claim
        (digest, {**block, "plaintext_bytes": block["plaintext_bytes"] + 1}),
    ]
    for index, (named, sent) in enumerate(cases):
        h = make()
        h.stage0.claimed_marker = h.stage0.claimed_marker.with_name(
            f"claimed-source-{index}"
        )
        h.stream = [stream]
        claim_message, _ = await h.claim(source_sha256=named)
        response = await h.post(
            "/owner-vm/v1/keys", owner.keys(claim_message, source=sent)
        )
        refused(response, "image_source_mismatch")
        assert not any(isinstance(e, tuple) and e[0] == "fetch" for e in h.log), index
        assert h.volume.written == bytearray(), index
        assert not {"open", "format", "copy_seed", "root_writer"} & set(h.volume.ops)
        status = await h.status()
        assert (status["stage"], status["refusal"]) == (
            "claimed",
            "image_source_mismatch",
        )
        assert len(h.register.extended) == 1  # the ownership event only
        if named is not None and sent != "seed":
            await h.keys(
                claim_message, source=block
            )  # the claimed image is still accepted
            assert (await h.status())["stage"] == "ready_for_commit", index


@pytest.mark.asyncio
async def test_the_image_url_is_not_bound_by_the_claim(make, owner):
    """The URL is a short-lived read grant the client mints after the claim: only the image's digests and
    size are in source_sha256, so the keys message may name any URL (stage 0 then checks the bytes).
    """
    stream, block = _image(url="https://a.example/i")
    h = make()
    h.stream = [stream]
    claim_message, _ = await h.claim(source_sha256=image_source_sha256(block))
    await h.keys(
        claim_message, source={**block, "url": "https://storage.example/b/o?sig=1"}
    )
    assert (await h.status())["stage"] == "ready_for_commit"
    assert ("fetch", "https://storage.example/b/o?sig=1") in h.log
